"""Cleveland Gradient Boosting açıklama deneylerini yeniden üretir."""

import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
SEED = 20261204
REPEATS = 10
PERTURBATIONS = 30
LIME_SAMPLES = 1500
PERM_REPEATS = 30
CUTS = (0, 26, 51, 77, 102)
METHODS = ("TreeSHAP", "LIME", "Permütasyon")
BASELINE = "Merkeze uzaklık"
RANDOM = "Rastgele sıra"
FILLS = ("Medyan/mod", "16 eğitim kaydı")
CONTINUOUS = {"age": 1, "trestbps": 1, "chol": 1, "thalach": 1, "oldpeak": 0.1}


def tau(left, right):
    return float(kendalltau(left, right, variant="b").statistic)


def stats(frame, groups, measures):
    result = frame.groupby(groups, sort=False, dropna=False)[measures].agg(
        ["mean", "std", "count"]
    )
    result.columns = ["_".join(column) for column in result.columns]
    return result.reset_index()


def ranked(values, tie_order):
    return np.lexsort((tie_order, -np.asarray(values)))


def agreement(left, right, tie_order):
    a, b = ranked(left, tie_order), ranked(right, tie_order)
    return {
        "tau": tau(left, right),
        "top1": int(a[0] == b[0]),
        "top3": len(set(a[:3]) & set(b[:3])) / 3,
    }


class Experiment:
    def __init__(self, data, out):
        self.model = joblib.load(data / "bb_model.pkl")
        train = joblib.load(data / "X_train.pkl")
        test = joblib.load(data / "X_test.pkl")
        self.names = list(train.columns)
        self.train = train.to_numpy(dtype=float)
        self.test = test.to_numpy(dtype=float)
        self.y_train = np.asarray(joblib.load(data / "y_train.pkl"))
        self.y_test = np.asarray(joblib.load(data / "y_test.pkl"))
        self.ids = list(test.index)
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.cont = [self.names.index(name) for name in CONTINUOUS]
        self.cat = [i for i in range(len(self.names)) if i not in self.cont]
        self.size = len(self.names)
        self.center = np.median(self.train, axis=0)
        self.center[self.cat] = [
            train.iloc[:, i].mode().iloc[0] for i in self.cat
        ]
        self.scale = self.train.std(axis=0, ddof=1)
        self.lower, self.upper = self.train.min(axis=0), self.train.max(axis=0)
        rng = np.random.default_rng(SEED)
        self.ties = rng.permutation(self.size)
        self.donors = self.train[rng.choice(len(self.train), 16, replace=False)]
        self.prob = self.predict(self.model, self.test)
        self.auc_train = roc_auc_score(
            self.y_train, self.predict(self.model, self.train)
        )
        self.auc_test = roc_auc_score(self.y_test, self.prob)
        assert self.model.estimators_.size == CUTS[-1]
        np.testing.assert_allclose([self.auc_train, self.auc_test], [0.9365, 0.9665], atol=0.00005, rtol=0)

    def frame(self, rows):
        return pd.DataFrame(rows, columns=self.names)

    def predict(self, model, rows):
        return model.predict_proba(self.frame(rows))[:, 1]

    def explain(self, model, rows, methods=METHODS, model_seed=SEED):
        scores = {}
        if "TreeSHAP" in methods:
            explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
            contributions = np.asarray(explainer.shap_values(rows))
            raw = model.decision_function(self.frame(rows))
            np.testing.assert_allclose(
                contributions.sum(axis=1) + float(np.ravel(explainer.expected_value)[0]),
                raw, atol=1e-7, rtol=0,
            )
            scores["TreeSHAP"] = np.abs(contributions)
        if "LIME" in methods:
            explainer = LimeTabularExplainer(
                self.train, feature_names=self.names, categorical_features=self.cat,
                class_names=["0", "1"], feature_selection="none", random_state=model_seed,
            )
            weights = np.zeros((len(rows), self.size))
            for i, row in enumerate(rows):
                # Her satırda ortak rastgele sayılar, model/girdi etkisini ayırır.
                explainer.random_state.seed(model_seed)
                explainer.base.random_state.seed(model_seed)
                if explainer.discretizer is not None:
                    explainer.discretizer.random_state.seed(model_seed)
                explanation = explainer.explain_instance(
                    row, lambda x: model.predict_proba(self.frame(x)), labels=(1,),
                    num_features=self.size, num_samples=LIME_SAMPLES,
                )
                for feature, weight in explanation.local_exp[1]:
                    weights[i, feature] = abs(weight)
            scores["LIME"] = weights
        if "Permütasyon" in methods:
            importance = permutation_importance(
                model, self.frame(self.train), self.y_train, scoring="roc_auc",
                n_repeats=PERM_REPEATS, random_state=SEED,
            ).importances_mean
            scores["Permütasyon"] = np.broadcast_to(importance, (len(rows), self.size))
        return scores

    def baseline(self, rows):
        dist = np.abs(rows - self.center) / self.scale
        dist[:, self.cat] = rows[:, self.cat] != self.center[self.cat]
        return dist

    def save(self, label, rows, groups, metrics):
        frame = pd.DataFrame(rows)
        frame.to_csv(self.out / f"{label}_ham.csv", index=False)
        summary = stats(frame, groups, metrics)
        summary.to_csv(self.out / f"{label}.csv", index=False)
        return summary

    def sanity(self, originals):
        rows, quality = [], []
        rng = np.random.default_rng(SEED + 1)
        methods = METHODS[:2]
        distance = self.baseline(self.test)

        for repetition in range(REPEATS):
            model = deepcopy(self.model)
            offset = 0
            for cut in CUTS:
                for estimator in model.estimators_[::-1, 0][offset:cut]:
                    tree = estimator.tree_
                    leaves = np.flatnonzero(tree.children_left == -1)
                    values = tree.value[leaves, 0, 0].copy()
                    if len(leaves) > 1 and np.ptp(values) > 0:
                        candidate = rng.permutation(values)
                        while np.array_equal(candidate, values):
                            candidate = rng.permutation(values)
                        tree.value[leaves, 0, 0] = candidate
                offset = cut
                label = f"{cut} ağaç"
                current = self.explain(model, self.test, methods) if cut else originals
                self.sanity_rows(rows, quality, label, repetition, model, originals, current, distance, rng)
            shuffled_labels = rng.permutation(self.y_train)
            shuffled = clone(self.model).fit(self.frame(self.train), shuffled_labels)
            current = self.explain(shuffled, self.test, methods)
            self.sanity_rows(
                rows, quality, "Karışık etiket", repetition, shuffled, originals,
                current, distance, rng, fit_labels=shuffled_labels,
            )

        pd.DataFrame(quality).to_csv(self.out / "sanity_model_ham.csv", index=False)
        stats(
            pd.DataFrame(quality), ["step"], ["train_auc", "train_fit_auc", "test_auc", "pred_shift"]
        ).to_csv(self.out / "sanity_model.csv", index=False)
        self.save("sanity", rows, ["step", "method"], ["tau"])

    def sanity_rows(self, rows, quality, step, rep, model, originals, current, distance, rng, fit_labels=None):
        predictions = self.predict(model, self.test)
        train_predictions = self.predict(model, self.train)
        training_targets = self.y_train if fit_labels is None else fit_labels
        quality.append({
            "step": step, "repeat": rep, "train_auc": roc_auc_score(self.y_train, train_predictions),
            "train_fit_auc": roc_auc_score(training_targets, train_predictions),
            "test_auc": roc_auc_score(self.y_test, predictions),
            "pred_shift": np.abs(predictions - self.prob).mean(),
        })
        for method, before, after in (
            ("TreeSHAP", originals["TreeSHAP"], current["TreeSHAP"]),
            ("LIME", originals["LIME"], current["LIME"]),
            (BASELINE, distance, distance),
            (RANDOM, rng.random(distance.shape), rng.random(distance.shape)),
        ):
            rows.extend(
                {"step": step, "repeat": rep, "method": method, "case": i, "tau": tau(a, b)}
                for i, (a, b) in enumerate(zip(before, after))
            )

    def faithfulness(self, scores):
        rows, curves = [], []
        rng = np.random.default_rng(SEED + 2)
        grid = np.linspace(0, 1, self.size + 1)
        for i, row in enumerate(self.test):
            orders = {
                method: [ranked(values[i], self.ties)] for method, values in scores.items()
            }
            orders[RANDOM] = [rng.permutation(self.size) for _ in range(REPEATS)]
            for method, rankings in orders.items():
                for rep, order in enumerate(rankings):
                    mask = np.arange(self.size + 1)[:, None] > np.argsort(order)[None, :]
                    for fill, background in zip(FILLS, (self.center[None, :], self.donors)):
                        # Her k için aynı bağışçı kümesi kullanılır.
                        keep = row[None, None, :]
                        replace = background[None, :, :]
                        removed = np.where(mask[:, None, :], replace, keep)
                        added = np.where(mask[:, None, :], keep, replace)
                        delete = np.abs(
                            self.predict(self.model, removed.reshape(-1, self.size))
                            .reshape(len(grid), -1).mean(axis=1) - self.prob[i]
                        )
                        insert = np.abs(
                            self.predict(self.model, added.reshape(-1, self.size))
                            .reshape(len(grid), -1).mean(axis=1) - self.prob[i]
                        )
                        np.testing.assert_allclose([delete[0], insert[-1]], 0, atol=1e-12)
                        rows.append({
                            "case": i, "repeat": rep, "method": method, "fill": fill,
                            "deletion": np.trapezoid(delete, grid),
                            "insertion": np.trapezoid(insert, grid),
                        })
                        curves.extend(
                            {"case": i, "repeat": rep, "method": method, "fill": fill,
                             "k": k, "deletion": d, "insertion": a}
                            for k, (d, a) in enumerate(zip(delete, insert))
                        )
        metrics = ["deletion", "insertion"]
        by_case = pd.DataFrame(rows).groupby(
            ["case", "method", "fill"], sort=False, as_index=False
        )[metrics].mean()
        self.save("faithfulness", by_case.to_dict("records"), ["fill", "method"], metrics)
        pd.DataFrame(rows).to_csv(self.out / "faithfulness_tekrar.csv", index=False)
        comparison = by_case[by_case.method.isin(METHODS)]
        fill_taus = []
        for case, values in comparison.groupby("case"):
            for metric in metrics:
                pivot = values.pivot(index="method", columns="fill", values=metric)
                fill_taus.append({"case": case, "metric": metric, "tau": tau(*[pivot[f] for f in FILLS])})
        self.save("faithfulness_tau", fill_taus, ["metric"], ["tau"])
        curve_frame = pd.DataFrame(curves).groupby(
            ["case", "method", "fill", "k"], sort=False, as_index=False
        )[metrics].mean()
        curve_summary = stats(curve_frame, ["fill", "method", "k"], metrics)
        curve_summary.to_csv(self.out / "faithfulness_curves.csv", index=False)
        self.plot(curve_summary)

    def plot(self, curves):
        fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.05), sharex=True, sharey=True)
        marks = {"TreeSHAP": "-", "LIME": "--", "Permütasyon": "-.", BASELINE: ":", RANDOM: "--"}
        colors = dict(zip(marks, ("#005887", "#B04416", "#367145", "#6C4487", "#555555")))
        for row, fill in enumerate(FILLS):
            for col, metric in enumerate(("deletion", "insertion")):
                ax = axes[row, col]
                for method, style in marks.items():
                    subset = curves[(curves.fill == fill) & (curves.method == method)]
                    ax.plot(subset.k, subset[f"{metric}_mean"], style, label=method, color=colors[method], lw=1.65)
                ax.set_title(f"{'Silme' if col == 0 else 'Ekleme'} — {fill}", fontsize=9)
                ax.set_xticks([0, 3, 6, 9, 13])
                ax.grid(alpha=0.25)
        fig.supxlabel("Değiştirilen / geri eklenen öznitelik sayısı (k)", fontsize=9, y=.115)
        fig.supylabel("Orijinal olasılıktan mutlak fark", fontsize=9, x=.025)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=5, fontsize=8)
        fig.subplots_adjust(left=.14, right=.98, top=.94, bottom=.24, wspace=.14, hspace=.4)
        fig.savefig(self.out / "sadakat.png", dpi=220)
        plt.close(fig)

    def stability(self, scores):
        rows, predictions = [], []
        rng = np.random.default_rng(SEED + 3)
        distance = scores[BASELINE]
        for i, original in enumerate(self.test):
            variants = np.broadcast_to(original, (PERTURBATIONS, self.size)).copy()
            directions = rng.choice([-1, 1], (PERTURBATIONS, len(self.cont)))
            variants[:, self.cont] += directions * list(CONTINUOUS.values())
            variants[:, self.cont] = np.clip(
                variants[:, self.cont], self.lower[self.cont], self.upper[self.cont]
            )
            probabilities = self.predict(self.model, variants)
            changes = np.abs(probabilities - self.prob[i])
            unchanged = (probabilities >= .5) == (self.prob[i] >= .5)
            accepted = unchanged & (changes <= .02)
            predictions.extend(
                {"case": i, "repeat": j, "shift": changes[j], "same_label": int(unchanged[j]),
                 "accepted": int(accepted[j])}
                for j in range(PERTURBATIONS)
            )
            if not accepted.any():
                continue
            values = self.explain(self.model, variants[accepted], METHODS[:2])
            values[BASELINE] = self.baseline(variants[accepted])
            values["Permütasyon"] = np.broadcast_to(scores["Permütasyon"][i], (accepted.sum(), self.size))
            for method, matrix in values.items():
                before = distance[i] if method == BASELINE else scores[method][i]
                rows.extend(
                    {"case": i, "repeat": j, "method": method, **agreement(before, after, self.ties)}
                    for j, after in zip(np.flatnonzero(accepted), matrix)
                )
            rows.extend(
                {"case": i, "repeat": j, "method": RANDOM,
                 **agreement(rng.random(self.size), rng.random(self.size), self.ties)}
                for j in np.flatnonzero(accepted)
            )
        metrics = ["tau", "top1", "top3"]
        self.save("stability", rows, ["method"], metrics)
        frame = pd.DataFrame(predictions)
        frame["subset"] = "Tümü"
        selected = frame[frame.accepted == 1].assign(subset="Kabul edilen")
        self.save(
            "stability_model", pd.concat([frame, selected]).to_dict("records"),
            ["subset"], ["shift", "same_label", "accepted"],
        )

    def agreement_study(self, scores):
        rng = np.random.default_rng(SEED + 4)
        calibration, evaluation = np.split(rng.permutation(len(self.test)), [30])
        pairs = list(combinations(METHODS, 2))
        rows = [
            {"case": i, "pair": f"{a} – {b}", "subset": "Seçim" if i in calibration else "Sınama",
             **agreement(scores[a][i], scores[b][i], self.ties)}
            for a, b in pairs for i in range(len(self.test))
        ]
        self.save("agreement", rows, ["pair", "subset"], ["tau", "top1", "top3"])
        self.save(
            "agreement_all", [dict(row, subset="Tümü") for row in rows],
            ["pair"], ["tau", "top1", "top3"],
        )
        controls = []
        for i in range(len(self.test)):
            controls.append({
                "case": i, "pair": "TreeSHAP – Merkeze uzaklık",
                **agreement(scores["TreeSHAP"][i], scores[BASELINE][i], self.ties),
            })
            for rep in range(REPEATS):
                controls.append({
                    "case": i, "pair": "TreeSHAP – Rastgele sıra", "repeat": rep,
                    **agreement(scores["TreeSHAP"][i], rng.random(self.size), self.ties),
                })
        self.save("agreement_controls", controls, ["pair"], ["tau", "top1", "top3"])
        self.hypothesis(scores, calibration, evaluation, pairs)

    def hypothesis(self, scores, calibration, evaluation, pairs):
        def avg_tau(pair):
            a, b = pair
            return np.nanmean([tau(scores[a][i], scores[b][i]) for i in calibration])

        a, b = min(pairs, key=avg_tau)
        alternative = next(method for method in METHODS if method not in (a, b))
        rows = []
        if b == "Permütasyon":
            # Alternatif yerel açıklama ile aynı kapsam müdahalesi özgüllük kontrolüdür.
            for method in (a, alternative):
                aggregate = scores[method][calibration].mean(axis=0)
                comparator = scores[b][0]
                after = tau(aggregate, comparator)
                for i in evaluation:
                    before = tau(scores[method][i], comparator)
                    rows.append({
                        "case": i, "pair": f"{method} – {b}", "selected": int(method == a),
                        "before": before, "after": after, "delta": after - before,
                    })
        else:
            # LIME'ın yerel örnekleme tohumu değiştiğinde farkın büyüklüğü.
            for seed in range(SEED + 10, SEED + 15):
                rerun = self.explain(self.model, self.test[evaluation], ("LIME",), seed)["LIME"]
                for j, i in enumerate(evaluation):
                    before = tau(scores[a][i], scores[b][i])
                    after = tau(scores[a][i], rerun[j])
                    rows.append({
                        "case": i, "pair": f"{a} – {b}", "selected": 1, "seed": seed,
                        "before": before, "after": after, "delta": after - before,
                        "lime_tau": tau(scores[b][i], rerun[j]),
                    })
        measures = ["before", "after", "delta"]
        if "lime_tau" in rows[0]:
            measures.append("lime_tau")
        self.save("hypothesis", rows, ["pair", "selected"], measures)

    def run(self):
        print("Özgün model ve açıklamalar", flush=True)
        scores = self.explain(self.model, self.test)
        scores[BASELINE] = self.baseline(self.test)
        pd.DataFrame({
            "case": range(len(self.test)), "source_index": self.ids,
            "y": self.y_test, "p": self.prob,
        }).to_csv(self.out / "test_cases.csv", index=False)
        print("Akıl sağlığı", flush=True)
        self.sanity(scores)
        print("Sadakat", flush=True)
        self.faithfulness(scores)
        print("Kararlılık", flush=True)
        self.stability(scores)
        print("Uyuşma ve hipotez sınaması", flush=True)
        self.agreement_study(scores)
        print(f"Sonuçlar: {self.out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    Experiment(args.data, args.out).run()
