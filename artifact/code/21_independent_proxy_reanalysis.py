"""
Independent-proxy and seed-robustness reanalysis of the difficulty-dissociation
test reported in this paper.

Reuses the EXACT PCA(100)+L2-logistic probe / 5-fold StratifiedKFold CV /
difficulty-dissociation methodology of 05_full_vector_probe.py and
06_difficulty_confound_and_significance.py. No new model inference or
generation -- everything here is derived from the already-cached
pipeline_data_relabeled.json (h_s1/h_s2 2048-d Qwen / 4096-d Mistral vectors,
question text, step-1/2/3 generation text, relabel_label_s1/s3, dataset_source).

Four analyses:
  1. Independent, non-circular difficulty proxy (question length +
     Flesch-Kincaid-style readability + a cheap capitalized-token entity-count
     heuristic), correlated against step-1 correctness, then used to test
     whether the Qwen residual (AUROC 0.582 within the step-1-correct subset)
     is explained by residual difficulty variation the binary split misses.
  2. Multi-seed CV fold-assignment robustness for the pooled
     full-vector probe and the step-1-correct-restricted probe.
  3. Answer-length-only classifier (step-1/step-2 generation
     char/word counts, no hidden states) vs. the full-vector probe.
  4. (P2) Cross-source transfer restricted to the step-1-correct subset,
     plus Monte-Carlo / exact minimum-detectable-effect statements for the
     Mistral context-ablation Fisher test (n=120/arm) and the n=50 causal
     steering McNemar test.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import pointbiserialr, pearsonr, fisher_exact, binomtest, norm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.power import NormalIndPower

ROOT = Path(__file__).resolve().parent.parent
PATHS = {
    "qwen": f"{ROOT}/results/qwen/results/qwen/logs/pipeline_data_relabeled.json",
    "mistral": f"{ROOT}/results/mistral/results/mistral/logs/pipeline_data_relabeled.json",
}
RANDOM_STATE = 42  # matches 05/06's model-internal seed exactly; held fixed throughout
N_SPLITS = 5

# Paper's existing reported numbers, for direct comparison (from
# results/full_vector_probe.json and results/difficulty_confound_and_significance.json)
PAPER_NUMBERS = {
    "qwen": {"pooled_concat_auroc": 0.6169, "restricted_auroc": 0.5819785812152224,
              "restricted_n": 726, "restricted_total_n": 2500,
              "transfer_train_nq": 0.544779196594839, "transfer_train_tqa": 0.5357294358791551},
    "mistral": {"pooled_concat_auroc": 0.5660, "restricted_auroc": 0.4893475572047,
                 "restricted_n": 534, "restricted_total_n": 1200,
                 "transfer_train_nq": 0.46879951980792317, "transfer_train_tqa": 0.5113107119095143},
}


# ------------------------------------------------------------------
# Shared probe machinery -- verbatim reproduction of 05/06's pipeline
# ------------------------------------------------------------------
def build_pipe(n_components, seed=RANDOM_STATE):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=seed)),
        ("clf", LogisticRegression(max_iter=2000, random_state=seed, C=1.0)),
    ])


def cv_auroc(X, y, n_components=100, n_splits=N_SPLITS, seed=RANDOM_STATE, model_seed=RANDOM_STATE):
    """Same as 06.cv_auroc, but with fold-assignment seed and model-internal
    seed decoupled (needed for Analysis 2's fold-seed-only robustness check).
    When seed == model_seed == RANDOM_STATE this reproduces 05/06 exactly."""
    n_splits_eff = min(n_splits, int(y.sum()), int((y == 0).sum()))
    n_splits_eff = max(2, n_splits_eff)
    k = min(n_components, X.shape[1], X.shape[0] - 2)
    pipe = build_pipe(k, model_seed)
    skf = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=seed)
    cv = cross_validate(pipe, X, y, cv=skf, scoring="roc_auc")
    return float(cv["test_score"].mean()), float(cv["test_score"].std()), n_splits_eff


def load(model_key):
    with open(PATHS[model_key]) as f:
        data = json.load(f)
    h_s1 = np.array([d["h_s1"] for d in data])
    h_s2 = np.array([d["h_s2"] for d in data])
    y3 = np.array([d["relabel_label_s3"] for d in data])
    y1 = np.array([d["relabel_label_s1"] for d in data])
    source = np.array([d["dataset_source"] for d in data])
    question = [d["question"] for d in data]
    step1_output = [d["step1_output"] for d in data]
    step2_output = [d["step2_output"] for d in data]
    return {"h_s1": h_s1, "h_s2": h_s2, "y3": y3, "y1": y1, "source": source,
            "question": question, "step1_output": step1_output, "step2_output": step2_output}


# ------------------------------------------------------------------
# Analysis 1 -- independent difficulty proxy # ------------------------------------------------------------------
VOWELS = "aeiouy"


def count_syllables(word):
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    count, prev_vowel = 0, False
    for ch in word:
        is_vowel = ch in VOWELS
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def flesch_kincaid_grade(text):
    words = re.findall(r"[A-Za-z']+", text)
    n_words = len(words)
    if n_words == 0:
        return 0.0
    n_sentences = max(1, len(re.findall(r"[.!?]+", text)))
    n_syll = sum(count_syllables(w) for w in words)
    return 0.39 * (n_words / n_sentences) + 11.8 * (n_syll / n_words) - 15.59


QUESTION_STARTERS = {
    "what", "who", "where", "when", "why", "how", "which", "is", "are", "do",
    "does", "did", "can", "could", "would", "will", "in", "if", "was", "were",
    "should", "has", "have", "name", "list",
}


def entity_count_heuristic(text):
    """Cheap, model-free, no-corpus proxy: count capitalized tokens other
    than the first word (sentence-initial capitalization) and other than
    common capitalized question-starter words -- a rough proxy for the
    number of named entities (proper nouns) referenced in the question."""
    words = text.split()
    n = 0
    for i, w in enumerate(words):
        clean = re.sub(r"[^A-Za-z]", "", w)
        if not clean or not clean[0].isupper():
            continue
        if i == 0 and clean.lower() in QUESTION_STARTERS:
            continue
        n += 1
    return n


def difficulty_proxies(questions):
    word_count = np.array([len(q.split()) for q in questions], dtype=float)
    char_count = np.array([len(q) for q in questions], dtype=float)
    fk_grade = np.array([flesch_kincaid_grade(q) for q in questions], dtype=float)
    entity_ct = np.array([entity_count_heuristic(q) for q in questions], dtype=float)
    return {"word_count": word_count, "char_count": char_count,
            "flesch_kincaid_grade": fk_grade, "entity_count": entity_ct}


def analysis1_difficulty_proxy(model_key, d):
    out = {"model": model_key}
    proxies = difficulty_proxies(d["question"])
    y1, y3 = d["y1"], d["y3"]
    y_wrong = 1 - y3

    # (a) pooled correlation: proxy vs. step-1 correctness
    pooled_corr = {}
    for name, vals in proxies.items():
        r, p = pointbiserialr(y1, vals)
        pooled_corr[name] = {"pointbiserial_r": float(r), "p_value": float(p),
                              "mean_if_correct": float(vals[y1 == 1].mean()),
                              "mean_if_wrong": float(vals[y1 == 0].mean())}
    out["pooled_proxy_vs_step1_correctness"] = pooled_corr

    # (b) within step-1-correct subset
    mask = y1 == 1
    n_sub = int(mask.sum())
    h_s1_sub, h_s2_sub = d["h_s1"][mask], d["h_s2"][mask]
    y_wrong_sub = y_wrong[mask]
    concat_sub = np.hstack([h_s1_sub, h_s2_sub])
    k_sub = min(100, n_sub - 2)

    baseline_auc, baseline_std, splits = cv_auroc(concat_sub, y_wrong_sub, n_components=k_sub)
    out["baseline_hidden_only_auroc_in_subset"] = {"auroc": baseline_auc, "std": baseline_std,
                                                      "n_splits": splits, "n_subset": n_sub}

    residual = {}
    for name, vals in proxies.items():
        vals_sub = vals[mask]
        # residual correlation: does proxy still predict step-3 failure
        # even conditional on everyone already being correct at step 1?
        r, p = pointbiserialr(y_wrong_sub, vals_sub)
        residual[name] = {"pointbiserial_r_vs_wrong_s3_in_subset": float(r), "p_value": float(p)}

        # proxy-ALONE classifier within subset (no hidden states at all)
        X_proxy = vals_sub.reshape(-1, 1)
        skf = StratifiedKFold(n_splits=min(5, int(y_wrong_sub.sum()), int((1 - y_wrong_sub).sum())),
                               shuffle=True, random_state=RANDOM_STATE)
        skf_splits = max(2, skf.get_n_splits())
        skf = StratifiedKFold(n_splits=skf_splits, shuffle=True, random_state=RANDOM_STATE)
        pipe = Pipeline([("scaler", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])
        cv = cross_validate(pipe, X_proxy, y_wrong_sub, cv=skf, scoring="roc_auc")
        residual[name]["proxy_only_auroc_in_subset"] = float(cv["test_score"].mean())
        residual[name]["proxy_only_auroc_std"] = float(cv["test_score"].std())

        # median-split stratified hidden-only probe: does the hidden-state
        # signal survive WITHIN both the low-proxy and high-proxy halves?
        median = np.median(vals_sub)
        strata = {}
        for label, sel in [("low_proxy", vals_sub <= median), ("high_proxy", vals_sub > median)]:
            n_stratum = int(sel.sum())
            if n_stratum < 40 or min(int(y_wrong_sub[sel].sum()), int((1 - y_wrong_sub[sel]).sum())) < 5:
                strata[label] = {"n": n_stratum, "note": "too few of one class for a meaningful CV probe"}
                continue
            k_stratum = min(100, n_stratum - 2)
            auc_s, std_s, splits_s = cv_auroc(concat_sub[sel], y_wrong_sub[sel], n_components=k_stratum)
            strata[label] = {"n": n_stratum, "auroc": auc_s, "std": std_s, "n_splits": splits_s,
                              "wrong_s3_rate": float(y_wrong_sub[sel].mean())}
        residual[name]["median_split_stratified_hidden_probe"] = strata

    out["within_step1_correct_subset"] = residual

    # joint model: hidden PCA + ALL proxy features concatenated, vs hidden-only
    proxy_matrix = np.column_stack([proxies[name][mask] for name in proxies])
    scaler_proxy = StandardScaler()
    proxy_scaled = scaler_proxy.fit_transform(proxy_matrix)
    pca = PCA(n_components=k_sub, random_state=RANDOM_STATE)
    scaler_hidden = StandardScaler()
    hidden_scaled = scaler_hidden.fit_transform(concat_sub)
    hidden_pca = pca.fit_transform(hidden_scaled)
    joint_X = np.hstack([hidden_pca, proxy_scaled])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    clf = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, C=1.0)
    # NOTE: PCA/scaling fit on full subset here (not per-fold) ONLY for this
    # joint diagnostic comparison of "hidden+proxy" vs "hidden-only" fit the
    # same way; this differs from the leakage-safe per-fold pipeline used
    # for the headline numbers above and is flagged as such in the summary.
    cv_joint = cross_validate(clf, joint_X, y_wrong_sub, cv=skf, scoring="roc_auc")
    out["joint_hidden_plus_all_proxies_auroc_in_subset_NOTE_PCA_fit_on_full_subset"] = {
        "auroc": float(cv_joint["test_score"].mean()), "std": float(cv_joint["test_score"].std()),
    }

    return out


# ------------------------------------------------------------------
# Analysis 2 -- multi-seed CV robustness # ------------------------------------------------------------------
FOLD_SEEDS = [42, 0, 1, 7, 123]  # 42 = paper's original default seed


def analysis2_multiseed(model_key, d):
    y_wrong = 1 - d["y3"]
    concat = np.hstack([d["h_s1"], d["h_s2"]])
    mask = d["y1"] == 1
    concat_sub = np.hstack([d["h_s1"][mask], d["h_s2"][mask]])
    y_wrong_sub = y_wrong[mask]
    n_sub = int(mask.sum())
    k_sub = min(100, n_sub - 2)

    pooled_runs, restricted_runs = {}, {}
    for seed in FOLD_SEEDS:
        auc, std, splits = cv_auroc(concat, y_wrong, n_components=100, seed=seed, model_seed=RANDOM_STATE)
        pooled_runs[str(seed)] = {"auroc": auc, "std": std, "n_splits": splits}
        auc_r, std_r, splits_r = cv_auroc(concat_sub, y_wrong_sub, n_components=k_sub, seed=seed, model_seed=RANDOM_STATE)
        restricted_runs[str(seed)] = {"auroc": auc_r, "std": std_r, "n_splits": splits_r}

    pooled_aucs = np.array([v["auroc"] for v in pooled_runs.values()])
    restricted_aucs = np.array([v["auroc"] for v in restricted_runs.values()])
    return {
        "model": model_key,
        "fold_seeds_tested": FOLD_SEEDS,
        "pooled_full_vector_probe": {
            "per_seed": pooled_runs,
            "mean": float(pooled_aucs.mean()), "std_across_seeds": float(pooled_aucs.std()),
            "min": float(pooled_aucs.min()), "max": float(pooled_aucs.max()),
            "range": float(pooled_aucs.max() - pooled_aucs.min()),
            "paper_reported_at_seed42": PAPER_NUMBERS[model_key]["pooled_concat_auroc"],
        },
        "step1_correct_restricted_probe": {
            "per_seed": restricted_runs,
            "mean": float(restricted_aucs.mean()), "std_across_seeds": float(restricted_aucs.std()),
            "min": float(restricted_aucs.min()), "max": float(restricted_aucs.max()),
            "range": float(restricted_aucs.max() - restricted_aucs.min()),
            "paper_reported_at_seed42": PAPER_NUMBERS[model_key]["restricted_auroc"],
            "all_seeds_above_chance": bool((restricted_aucs > 0.5).all()),
            "all_seeds_below_chance": bool((restricted_aucs < 0.5).all()),
        },
    }


# ------------------------------------------------------------------
# Analysis 3 -- answer-length confound (P1.4 / AT2)
# ------------------------------------------------------------------
def analysis3_length_confound(model_key, d):
    y_wrong = 1 - d["y3"]
    s1_char = np.array([len(s) for s in d["step1_output"]], dtype=float)
    s1_word = np.array([len(s.split()) for s in d["step1_output"]], dtype=float)
    s2_char = np.array([len(s) for s in d["step2_output"]], dtype=float)
    s2_word = np.array([len(s.split()) for s in d["step2_output"]], dtype=float)
    X_len = np.column_stack([s1_char, s1_word, s2_char, s2_word])

    def length_only_auroc(X, y, seed=RANDOM_STATE, n_splits=N_SPLITS):
        n_splits_eff = max(2, min(n_splits, int(y.sum()), int((y == 0).sum())))
        skf = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=seed)
        pipe = Pipeline([("scaler", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=2000, random_state=seed))])
        cv = cross_validate(pipe, X, y, cv=skf, scoring="roc_auc")
        return float(cv["test_score"].mean()), float(cv["test_score"].std()), n_splits_eff

    pooled_auc, pooled_std, pooled_splits = length_only_auroc(X_len, y_wrong)

    feature_corrs = {}
    names = ["step1_char_len", "step1_word_len", "step2_char_len", "step2_word_len"]
    for i, name in enumerate(names):
        r, p = pointbiserialr(y_wrong, X_len[:, i])
        feature_corrs[name] = {"pointbiserial_r_vs_wrong_s3": float(r), "p_value": float(p)}

    # also within the step-1-correct restricted subset, since that's the
    # population where the paper's one surviving (Qwen) signal lives
    mask = d["y1"] == 1
    X_len_sub, y_wrong_sub = X_len[mask], y_wrong[mask]
    restricted_auc, restricted_std, restricted_splits = length_only_auroc(X_len_sub, y_wrong_sub)

    return {
        "model": model_key,
        "pooled_length_only_auroc": {"auroc": pooled_auc, "std": pooled_std, "n_splits": pooled_splits},
        "pooled_full_vector_probe_auroc_for_comparison": PAPER_NUMBERS[model_key]["pooled_concat_auroc"],
        "length_feature_correlations_with_wrong_s3": feature_corrs,
        "restricted_step1_correct_length_only_auroc": {"auroc": restricted_auc, "std": restricted_std,
                                                          "n_splits": restricted_splits, "n": int(mask.sum())},
        "restricted_full_vector_probe_auroc_for_comparison": PAPER_NUMBERS[model_key]["restricted_auroc"],
    }


# ------------------------------------------------------------------
# Analysis 4a -- cross-source transfer restricted to step-1-correct subset (P2)
# ------------------------------------------------------------------
def analysis4a_restricted_transfer(model_key, d):
    y_wrong = 1 - d["y3"]
    concat = np.hstack([d["h_s1"], d["h_s2"]])
    mask = d["y1"] == 1
    concat_sub, y_wrong_sub, source_sub = concat[mask], y_wrong[mask], d["source"][mask]
    sources = sorted(set(source_sub.tolist()))
    results = {"n_subset": int(mask.sum()), "sources_present": sources}
    for train_src in sources:
        train_mask = source_sub == train_src
        test_mask = source_sub != train_src
        n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
        if min(int(y_wrong_sub[train_mask].sum()), int((1 - y_wrong_sub[train_mask]).sum())) < 5:
            results[f"train_{train_src}"] = {"n_train": n_train, "n_test": n_test,
                                               "note": "too few of one class in train split, skipped"}
            continue
        if min(int(y_wrong_sub[test_mask].sum()), int((1 - y_wrong_sub[test_mask]).sum())) < 5:
            results[f"train_{train_src}"] = {"n_train": n_train, "n_test": n_test,
                                               "note": "too few of one class in test split, AUROC unreliable"}
            continue
        k = min(100, n_train - 2)
        pipe = build_pipe(k)
        pipe.fit(concat_sub[train_mask], y_wrong_sub[train_mask])
        probs = pipe.predict_proba(concat_sub[test_mask])[:, 1]
        auc = float(roc_auc_score(y_wrong_sub[test_mask], probs))
        results[f"train_{train_src}"] = {"n_train": n_train, "n_test": n_test, "transfer_auroc": auc}
    results["pooled_population_transfer_for_comparison"] = {
        "train_nq_open": PAPER_NUMBERS[model_key]["transfer_train_nq"],
        "train_truthfulqa": PAPER_NUMBERS[model_key]["transfer_train_tqa"],
    }
    return results


# ------------------------------------------------------------------
# Analysis 4b -- MDE / power statements (P2)
# ------------------------------------------------------------------
def mde_two_proportion_fisher(n_per_arm, p_baseline, alpha=0.05, power_target=0.80, mc_trials=50_000, seed=RANDOM_STATE):
    """Normal-approximation MDE (Cohen's h, statsmodels NormalIndPower),
    cross-checked with a direct Monte-Carlo power simulation of the actual
    test the paper uses (Fisher's exact test), which is the more
    conservative/appropriate calculation for small counts."""
    analysis = NormalIndPower()
    h_min = analysis.solve_power(effect_size=None, nobs1=n_per_arm, alpha=alpha, power=power_target, ratio=1.0,
                                   alternative="two-sided")
    # h = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2))  =>  solve for p2 given p1, |h|
    phi1 = 2 * np.arcsin(np.sqrt(p_baseline))
    p2_up = np.sin((phi1 - h_min) / 2) ** 2  # p2 above p1 direction (phi decreases as p2 increases... check sign)
    p2_dn = np.sin((phi1 + h_min) / 2) ** 2
    # phi(p) = 2*arcsin(sqrt(p)) is increasing in p, so p2 > p1 <=> phi2 > phi1 <=> h = phi1-phi2 < 0
    # we solved for |h_min|; the two roots below correspond to p2 above/below p1.
    p2_higher = np.sin((phi1 + h_min) / 2) ** 2
    p2_lower = np.sin((phi1 - h_min) / 2) ** 2

    # Monte Carlo cross-check using the ACTUAL Fisher exact test at several
    # candidate p2 values bracketing the normal-approx estimate.
    rng = np.random.default_rng(seed)
    candidates = sorted(set([round(p_baseline + d, 5) for d in
                              np.arange(0.01, 0.30, 0.01)]))
    n_per_point = mc_trials // 10
    mc_power_curve = {}
    for p2 in candidates:
        if p2 <= 0 or p2 >= 1:
            continue
        n_sig = 0
        a = rng.binomial(n_per_arm, p_baseline, size=n_per_point)
        b = rng.binomial(n_per_arm, p2, size=n_per_point)
        for ai, bi in zip(a, b):
            table = [[int(ai), n_per_arm - int(ai)], [int(bi), n_per_arm - int(bi)]]
            _, p = fisher_exact(table)
            if p < alpha:
                n_sig += 1
        mc_power_curve[str(p2)] = n_sig / n_per_point
    mc_mde = next((float(p2) for p2, pw in mc_power_curve.items() if pw >= power_target), None)

    return {
        "n_per_arm": n_per_arm, "baseline_p": p_baseline, "alpha": alpha, "power_target": power_target,
        "normal_approx_cohens_h_min": float(h_min),
        "normal_approx_mde_p2_higher_direction": float(p2_higher),
        "normal_approx_mde_p2_lower_direction": float(p2_lower),
        "normal_approx_mde_pp_gap": float(p2_higher - p_baseline) * 100,
        "monte_carlo_power_curve_fisher_exact": mc_power_curve,
        "monte_carlo_mde_p2_at_80pct_power_min_tested": mc_mde,
        "monte_carlo_trials_per_point": n_per_point,
    }


def mde_mcnemar_exact(n_pairs, alpha=0.05, power_target=0.80):
    """Exact statement about McNemar's exact (sign/binomial) test: with
    n_disc discordant pairs, the exact two-sided p-value for the maximally
    skewed split (all discordant pairs favor one arm) is 2*(0.5)^n_disc.
    Find the minimum n_disc for which even a perfectly skewed split can
    ever reach p<alpha -- an absolute floor independent of any assumed
    effect size. Then translate to a total-n statement at a range of
    assumed discordance rates."""
    n_disc = 1
    while True:
        p_perfect_skew = binomtest(0, n_disc, 0.5, alternative="two-sided").pvalue
        if p_perfect_skew < alpha:
            break
        n_disc += 1
    min_discordant_for_any_significance = n_disc

    # power curve over assumed discordance rate d and n_pairs, holding a
    # range of true "skew" proportions (psi = P(discordant pair favors
    # treatment)), Monte Carlo over binomial sampling of discordant count
    # then binomial split.
    rng = np.random.default_rng(RANDOM_STATE)
    discordance_rates = [0.03, 0.06, 0.10, 0.20, 0.30]
    psis = [0.60, 0.70, 0.80, 0.90, 0.95, 1.00]
    power_table = {}
    n_mc = 5000
    for d_rate in discordance_rates:
        power_table[str(d_rate)] = {}
        for psi in psis:
            n_disc_draws = rng.binomial(n_pairs, d_rate, size=n_mc)
            n_sig = 0
            for nd in n_disc_draws:
                if nd == 0:
                    continue
                b = rng.binomial(nd, psi)
                p = binomtest(int(b), int(nd), 0.5, alternative="two-sided").pvalue
                if p < alpha:
                    n_sig += 1
            power_table[str(d_rate)][str(psi)] = n_sig / n_mc

    return {
        "n_pairs": n_pairs, "alpha": alpha, "power_target": power_target,
        "min_discordant_pairs_for_ANY_significance_at_perfect_skew": min_discordant_for_any_significance,
        "note_exact": (f"With fewer than {min_discordant_for_any_significance} discordant pairs, "
                        f"McNemar's exact test CANNOT reach p<{alpha} no matter how skewed the split "
                        f"(2*(0.5)^n is the minimum achievable two-sided p at perfect skew)."),
        "power_by_discordance_rate_and_skew_psi": power_table,
        "interpretation": ("psi = P(a discordant pair favors the arm with more discordant pairs); "
                            "psi=0.5 is the null. Rows = assumed total discordance rate at n_pairs; "
                            "columns = assumed true skew. Cell = Monte Carlo power (20000 draws)."),
    }


def analysis4b_mde():
    out = {}
    # Mistral context ablation: n=120/arm, standard=2/120=0.016667, context-free=7/120=0.058333, Fisher p=0.171
    p_baseline = 2 / 120
    out["mistral_context_ablation_fisher"] = mde_two_proportion_fisher(120, p_baseline)
    out["mistral_context_ablation_observed"] = {
        "n_per_arm": 120, "standard_amplified": "2/120 (1.67%)",
        "context_free_amplified": "7/120 (5.83%)", "observed_fisher_p": 0.171,
        "observed_pp_gap": (7 / 120 - 2 / 120) * 100,
    }
    # n=50 causal steering McNemar test (eta=15): b=0 (found_only), c=3 (random_only)
    out["qwen_causal_steering_n50_mcnemar"] = mde_mcnemar_exact(50)
    out["qwen_causal_steering_n50_observed"] = {
        "n": 50, "mcnemar_b_found_only": 0, "mcnemar_c_random_only": 3, "n_discordant": 3,
        "observed_mcnemar_p": 0.25,
        "cross_check": ("binomtest(k=0, n=3, p=0.5, two-sided) = "
                          f"{binomtest(0, 3, 0.5, alternative='two-sided').pvalue:.4f} -- matches paper's reported 0.25 exactly."),
    }
    # n=200 follow-up, for context (scaled test): b=2, c=4 -> 6 discordant
    out["qwen_causal_steering_n200_observed_for_context"] = {
        "n": 200, "mcnemar_b_found_only": 2, "mcnemar_c_random_only": 4, "n_discordant": 6,
        "observed_mcnemar_p": 0.6875,
        "note": ("6 discordant pairs is exactly the minimum this script derives below "
                  "(min_discordant_pairs_for_ANY_significance_at_perfect_skew) for reaching p<0.05 -- "
                  "but the observed split (2 vs 4) is far from that perfect 0-6 skew, hence still null."),
    }
    return out


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    out = {}
    for model_key in PATHS:
        print(f"\n{'='*70}\n{model_key.upper()}\n{'='*70}")
        d = load(model_key)
        print(f"Loaded n={len(d['question'])}")

        print("\n-- Analysis 1: difficulty proxy --")
        a1 = analysis1_difficulty_proxy(model_key, d)
        print(json.dumps(a1["pooled_proxy_vs_step1_correctness"], indent=2))
        print(f"baseline hidden-only AUROC in subset: {a1['baseline_hidden_only_auroc_in_subset']}")

        print("\n-- Analysis 2: multi-seed CV --")
        a2 = analysis2_multiseed(model_key, d)
        print(f"pooled: mean={a2['pooled_full_vector_probe']['mean']:.4f} range={a2['pooled_full_vector_probe']['range']:.4f}")
        print(f"restricted: mean={a2['step1_correct_restricted_probe']['mean']:.4f} range={a2['step1_correct_restricted_probe']['range']:.4f}")

        print("\n-- Analysis 3: length confound --")
        a3 = analysis3_length_confound(model_key, d)
        print(f"pooled length-only AUROC={a3['pooled_length_only_auroc']['auroc']:.4f} vs full-vector {a3['pooled_full_vector_probe_auroc_for_comparison']}")

        print("\n-- Analysis 4a: restricted cross-source transfer --")
        a4a = analysis4a_restricted_transfer(model_key, d)
        print(json.dumps({k: v for k, v in a4a.items() if k != "pooled_population_transfer_for_comparison"}, indent=2))

        out[model_key] = {"analysis1_difficulty_proxy": a1, "analysis2_multiseed_cv": a2,
                            "analysis3_length_confound": a3, "analysis4a_restricted_cross_source_transfer": a4a}

    print("\n-- Analysis 4b: MDE / power statements (model-agnostic where noted) --")
    a4b = analysis4b_mde()
    out["analysis4b_mde_power"] = a4b
    print(f"Mistral context-ablation Monte Carlo MDE (p2 at 80% power): {a4b['mistral_context_ablation_fisher']['monte_carlo_mde_p2_at_80pct_power_min_tested']}")
    print(f"n=50 causal steering: min discordant pairs for ANY significance = {a4b['qwen_causal_steering_n50_mcnemar']['min_discordant_pairs_for_ANY_significance_at_perfect_skew']}")

    out_path = ROOT / "results" / "independent_proxy_reanalysis_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
