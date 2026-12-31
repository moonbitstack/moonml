#!/usr/bin/env python3
"""Generate docs/api.html from pkg.generated.mbti files and /// source comments.

The generator also fills the small set of changing figures used by the static
pages (`<!--gen:name-->value<!--/gen-->`): module version, package count,
model count, GBDT strategy count, target count, and the number of API entries.
"""

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SRC = ROOT / "src"

PACKAGES = [
    ("moonml", SRC, "moonml", "Root facade re-exporting the core estimators and constructors."),
    ("moonml/spec", SRC / "spec", "spec", "Refused errors, NDArray helpers, estimator traits, pipelines and recipes, metrics, drift detectors, XAI and verification."),
    ("moonml/preprocess", SRC / "preprocess", "preprocess", "Scalers, imputation, SMOTE, encoders, target statistics and polynomial features."),
    ("moonml/linear", SRC / "linear", "linear", "Linear and kernel models: OLS, Ridge, Lasso, ElasticNet, GLMs, logistic and softmax regression, naive Bayes, SVM, MLP and more."),
    ("moonml/tree", SRC / "tree", "tree", "CART decision trees, random forests, extra trees, isolation forest and stacking utilities."),
    ("moonml/gbdt", SRC / "gbdt", "gbdt", "Unified GBDT regressor and classifier with Exact, Histogram, SecondOrder and Symmetric strategies plus boosting utilities."),
    ("moonml/neighbors", SRC / "neighbors", "neighbors", "K-nearest-neighbour regression and classification, kNN graph, local outlier factor and kernel density over moonvec/index backends."),
    ("moonml/cluster", SRC / "cluster", "cluster", "KMeans, DBSCAN, GMM, agglomerative clustering, PCA, NMF, spectral clustering and cellular automata."),
    ("moonml/conformal", SRC / "conformal", "conformal", "Distribution-free prediction intervals and sets: split conformal, CQR and adaptive conformal inference."),
    ("moonml/survival", SRC / "survival", "survival", "Survival analysis: Kaplan-Meier, Nelson-Aalen, Cox, Weibull AFT, concordance index and log-rank tests."),
    ("moonml/causal", SRC / "causal", "causal", "Causal inference: double machine learning partially linear regression, T-learner CATE and Qini coefficient."),
    ("moonml/auto", SRC / "auto", "auto", "AutoRegressor and AutoClassifier over k-fold CV, meta-features, ensemble weights and PSO/TPE tuning."),
    ("moonml/laws", SRC / "laws", "laws", "Executable laws for k-fold bounds, ridge positivity, partitions and tree depth."),
]

MODEL_PACKAGES = ["linear", "tree", "gbdt", "neighbors", "cluster", "preprocess", "auto"]
MODEL_EXCLUDE = {"TrialResult", "TuneResult", "Pipeline"}

FIELD_DOCS = {
    "BoostStrategy.Exact": "Evaluates every candidate split threshold for exact gradients.",
    "BoostStrategy.Histogram": "Bins features once and scores splits from histogram sums.",
    "BoostStrategy.SecondOrder": "Uses first- and second-order gradients for Newton-style leaf weights.",
    "BoostStrategy.Symmetric": "Fits oblivious trees with one split per depth level.",
    "IndexBackend.Flat": "Exhaustive linear scan over stored vectors.",
    "IndexBackend.KdTree": "KD-tree index for low-dimensional Euclidean searches.",
    "IndexBackend.Hnsw": "Hierarchical navigable small-world graph index.",
    "IndexBackend.IvfPq": "Inverted-file index with product-quantised candidates.",
    "Refused.Shape": "Input array shape or length is invalid.",
    "Refused.NotFitted": "The estimator was used before calling fit.",
    "Refused.Param": "A constructor or parameter is outside its valid range.",
    "Refused.Convergence": "An iterative numerical routine failed to converge.",
    "Refused.Data": "Input data or a column lookup is invalid.",
    "TrialResult.name": "Candidate model identifier, such as ridge_0.1 or gbdt_20.",
    "TrialResult.cv_mse": "Mean cross-validation mean squared error for the candidate.",
    "TuneResult.best_alpha": "Best ridge penalty found inside [alpha_min, alpha_max].",
    "TuneResult.best_cv_mse": "Cross-validation MSE at best_alpha.",
    "TuneResult.model": "Ridge model refitted on the full data with best_alpha.",
    "Kernel.Linear": "Linear kernel x·y.",
    "Kernel.Poly": "Polynomial kernel (gamma x·y + coef0)^degree.",
    "Kernel.Rbf": "Radial basis function kernel exp(-gamma ||x-y||²).",
    "Kernel.Sigmoid": "Sigmoid kernel tanh(gamma x·y + coef0).",
    "SplitCriterion.Gini": "Gini impurity gain.",
    "SplitCriterion.Entropy": "Shannon entropy information gain.",
    "Linkage.Single": "Distance between the closest pair of points.",
    "Linkage.Complete": "Distance between the farthest pair of points.",
    "Linkage.Average": "Average pairwise distance between clusters.",
    "Linkage.Ward": "Increase in within-cluster variance.",
    "ClfTrialResult.name": "Candidate classifier identifier.",
    "ClfTrialResult.cv_accuracy": "Mean cross-validation accuracy for the candidate.",
    "MetaFeatures.n_rows": "Number of rows in the dataset.",
    "MetaFeatures.n_cols": "Number of feature columns.",
    "MetaFeatures.log_ratio": "Log ratio of rows to columns.",
    "MetaFeatures.target_mean": "Mean of the training target.",
    "MetaFeatures.target_std": "Standard deviation of the training target.",
    "HistBin.grad": "Sum of first-order gradients in the bin.",
    "HistBin.hess": "Sum of second-order Hessians in the bin.",
    "HistBin.count": "Number of samples in the bin.",
    "ForecastMode.Recursive": "Recursive one-step-ahead forecasting using previous predictions as inputs.",
    "ForecastMode.Direct": "Direct forecasting with one model per horizon.",
    "ForecastMode.DirRec": "Direct-recursive forecasting combining direct multi-output models with recursion.",
}

FIELD_NAMES = {
    "coef": "Fitted coefficient vector, one entry per feature.",
    "intercept": "Fitted intercept term.",
    "fitted": "Whether the estimator has been fitted.",
    "alpha": "Regularisation strength.",
    "l1_ratio": "Mixing ratio between L1 and L2 penalties.",
    "max_iter": "Maximum number of optimisation iterations.",
    "tol": "Convergence tolerance.",
    "c": "Inverse regularisation strength.",
    "max_depth": "Maximum tree depth.",
    "min_samples_split": "Minimum samples required to split a node.",
    "n_estimators": "Number of trees in the ensemble.",
    "seed": "Seed controlling shuffling, sampling and initialisation.",
    "trees": "Fitted ensemble trees.",
    "in_dim": "Number of input features seen during fit.",
    "n_classes": "Number of classes seen during fit.",
    "root": "Root node of the fitted tree.",
    "learning_rate": "Shrinkage applied to each boosted tree.",
    "reg_lambda": "L2 regularisation on leaf values.",
    "strategy": "Boost strategy selected for fitting.",
    "base_score": "Initial prediction before boosting.",
    "k": "Number of neighbours or clusters.",
    "backend": "Index backend used for neighbour search.",
    "metric": "Distance metric used for neighbour search.",
    "index": "Fitted neighbour index.",
    "labels": "Class labels or cluster assignments.",
    "targets": "Regression targets stored for neighbour lookup.",
    "eps": "Neighbourhood radius for DBSCAN.",
    "min_samples": "Density threshold for DBSCAN.",
    "centroids": "Fitted cluster centroids.",
    "inertia": "Sum of squared distances to the nearest centroid.",
    "n_components": "Number of principal components.",
    "mean": "Per-column means learned during fit.",
    "components": "Principal axes as rows.",
    "explained_variance_ratio": "Fraction of variance explained by each component.",
    "folds": "Number of cross-validation folds.",
    "best_name": "Name of the candidate with the lowest CV MSE.",
    "best_cv_mse": "Cross-validation MSE of the best candidate.",
    "trials": "Cross-validation results for every candidate.",
    "ridge_model": "Fitted Ridge candidate, when selected.",
    "lasso_model": "Fitted Lasso candidate, when selected.",
    "rf_model": "Fitted random-forest candidate, when selected.",
    "gbdt_model": "Fitted GBDT candidate, when selected.",
    "lb": "Lower bound for every coefficient.",
    "ub": "Upper bound for every coefficient.",
    "l2": "L2 penalty on coefficients.",
    "status": "Solver status from moonopt.",
    "hidden": "Number of hidden units.",
    "lr": "Learning rate.",
    "epochs": "Number of training epochs.",
    "w1": "First-layer weights.",
    "b1": "First-layer biases.",
    "w2": "Output-layer weights.",
    "b2": "Output-layer bias.",
    "scale": "Per-column standard deviations (1.0 for constant columns).",
    "metadata": "Stored metadata.",
    "transformer": "Fitted feature transformer.",
    "regressor": "Fitted regression estimator.",
}

METHOD_DOCS = {
    "fit": "Fits the estimator on (x, y) and returns a fitted model.",
    "predict": "Predicts targets or labels for each row of x.",
    "predict_proba": "Returns class probabilities for each row of x.",
    "transform": "Transforms x with the fitted transformer.",
    "emit_mbt_predict": "Emits MoonBit source for a standalone prediction function.",
}

KIND_LABEL = {
    "function": "fn",
    "method": "method",
    "struct": "struct",
    "enum": "enum",
    "suberror": "error",
    "trait": "trait",
    "impl": "impl",
    "type": "type",
    "let": "let",
    "item": "item",
}


def esc(text):
    return html.escape(text, quote=False)


def attr(text):
    return html.escape(text, quote=True)


def md_inline(text):
    out = esc(text)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return out


def collect_source_docs(pkg_dir):
    docs = {}
    decl_re = re.compile(
        r"^pub(?:\([^)]*\))?\s+(?:fn(?:\[[^\]]*\])?\s+([A-Za-z0-9_:]+)|(?:struct|enum|suberror|trait)\s+([A-Za-z0-9_]+)|let\s+([A-Za-z0-9_]+))"
    )
    for path in sorted(pkg_dir.glob("*.mbt")):
        if path.name.endswith(("_test.mbt", "_wbtest.mbt")):
            continue
        pending = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("///"):
                content = line[3:].strip()
                if content and content != "|":
                    pending.append(content)
                continue
            if not line:
                pending = []
                continue
            if line.startswith("#"):
                continue
            m = decl_re.match(line)
            if m and pending:
                name = next(g for g in m.groups() if g)
                if re.match(r"^pub(?:\([^)]*\))?\s+fn", line):
                    key = "fn:" + name
                elif re.search(r"\b(struct|enum|suberror)\b", line.split("{")[0]):
                    key = "type:" + name
                elif re.search(r"\btrait\b", line.split("{")[0]):
                    key = "trait:" + name
                else:
                    key = "let:" + name
                docs.setdefault(key, " ".join(pending))
            pending = []
    return docs


def parse_mbti(text, short):
    lines = text.splitlines()
    items = []
    section = ""
    i = 0
    derive = []
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("// "):
            section = line[3:].strip()
            i += 1
            continue
        if not line or line.startswith("// Generated") or line.startswith("package ") or line.startswith("import"):
            if line == "import {":
                depth = 1
                i += 1
                while i < len(lines) and depth > 0:
                    depth += lines[i].count("{") - lines[i].count("}")
                    i += 1
                continue
            i += 1
            continue
        if line.startswith("#"):
            derive.append(line)
            i += 1
            continue
        if not line.startswith("pub"):
            i += 1
            continue
        block = [line]
        i += 1
        depth = line.count("{") - line.count("}")
        while depth > 0 and i < len(lines):
            b = lines[i].strip()
            block.append(b)
            depth += b.count("{") - b.count("}")
            i += 1
        item = parse_decl(block, derive[:], section, short)
        if item:
            items.append(item)
        derive = []
    return items


def parse_decl(block, derive, section, short):
    first = re.sub(r"\s+", " ", block[0])
    base = {
        "signature": first,
        "short": short,
        "section": section,
        "derive": derive,
        "fields": [],
        "methods": [],
        "owner": None,
    }
    m = re.match(r"pub(?:\([^)]*\))?\s+fn(?:\[[^\]]*\])?\s+([A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)?)", first)
    if m:
        name = m.group(1)
        if "::" in name:
            owner = name.split("::", 1)[0]
            return {**base, "kind": "method", "symbol": name, "owner": owner}
        return {**base, "kind": "function", "symbol": name}
    m = re.match(r"pub(?:\([^)]*\))?\s+impl\s+(.+?)\s+for\s+([A-Za-z0-9_]+)", first)
    if m:
        return {**base, "kind": "impl", "symbol": first, "owner": m.group(2)}
    m = re.match(r"pub(?:\([^)]*\))?\s+(struct|enum|suberror|trait)\s+([A-Za-z0-9_]+)", first)
    if m:
        kind = m.group(1)
        body = block[1:]
        if body and body[-1].endswith("}"):
            body = body[:-1]
        body = [b for b in body if b and b != "}"]
        fields = body if kind != "trait" else []
        methods = [b for b in body if b.startswith("fn ")] if kind == "trait" else []
        return {**base, "kind": kind, "symbol": m.group(2), "fields": fields, "methods": methods}
    m = re.match(r"pub(?:\([^)]*\))?\s+type\s+([A-Za-z0-9_]+)", first)
    if m:
        return {**base, "kind": "type", "symbol": m.group(1)}
    m = re.match(r"pub(?:\([^)]*\))?\s+let\s+([A-Za-z0-9_]+)", first)
    if m:
        return {**base, "kind": "let", "symbol": m.group(1)}
    return {**base, "kind": "item", "symbol": first}


def describe(item, docs):
    kind, sym = item["kind"], item["symbol"]
    if kind in ("function", "method"):
        key = "fn:" + sym
        if key in docs and docs[key].strip():
            return docs[key].strip()
        if sym in ("fit", "predict") and "::" not in sym:
            return METHOD_DOCS.get(sym, "")
        if "::" in sym:
            leaf = sym.split("::", 1)[1]
            owner = sym.split("::", 1)[0]
            if leaf in METHOD_DOCS:
                doc = METHOD_DOCS[leaf]
                doc = doc[:1].lower() + doc[1:] if doc else doc
                return "`%s` on `%s`: %s" % (leaf, owner, doc)
        return "Function `%s` in package `moonml`." % sym
    if kind in ("struct", "enum", "suberror"):
        key = "type:" + sym
        if key in docs and docs[key].strip():
            return docs[key].strip()
        return "Public %s `%s`." % (kind, sym)
    if kind == "trait":
        key = "trait:" + sym
        if key in docs and docs[key].strip():
            return docs[key].strip()
        return "Open trait `%s`." % sym
    if kind == "impl":
        owner = item.get("owner") or "its type"
        m = re.search(r"impl\s+(.+?)\s+for\s+" + re.escape(owner), item["signature"])
        trait = m.group(1).split(".")[-1] if m else "trait"
        return "Implements `%s` for `%s`." % (trait, owner)
    if kind == "let":
        key = "let:" + sym
        if key in docs and docs[key].strip():
            return docs[key].strip()
        return "Public value `%s`." % sym
    return "Public declaration `%s`." % sym


def member_name(line):
    m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*(.*))?", line)
    if not m:
        return line.strip(), ""
    return m.group(1), (m.group(2) or "").strip()


def field_doc(type_name, line, kind):
    leaf, rest = member_name(line)
    key = "%s.%s" % (type_name, leaf)
    if key in FIELD_DOCS:
        return FIELD_DOCS[key]
    if leaf in FIELD_NAMES:
        return FIELD_NAMES[leaf]
    if kind == "enum":
        return "Variant of `%s`." % type_name
    if kind == "suberror":
        return "Refusal variant of `%s`." % type_name
    return "Field `%s` of `%s`." % (leaf, type_name)


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s


def anchor_for(short, symbol):
    return "api-%s-%s" % (short, slug(symbol))


def render_item(item, docs):
    sym = item["symbol"]
    desc = describe(item, docs)
    anchor = anchor_for(item["short"], sym)
    kind_label = KIND_LABEL.get(item["kind"], item["kind"])
    search = " ".join([item["short"], kind_label, sym, item["signature"], desc]).lower()
    parts = [
        '<article class="api-item api-item--%s" id="%s" data-search="%s">' % (
            esc(item["kind"]), anchor, attr(search)),
        '<div class="api-item__sig">',
        '<span class="api-item__kind">%s</span>' % esc(kind_label),
        "<code>%s</code>" % esc(item["signature"]),
        '<a class="anchor" href="#%s" aria-label="Permalink to %s" title="Permalink">#</a>' % (anchor, attr(sym)),
        "</div>",
        '<p class="api-desc">%s</p>' % md_inline(desc),
    ]
    if item["kind"] in ("struct", "enum", "suberror") and item["fields"]:
        parts.append('<ul class="api-fields">')
        for line in item["fields"]:
            doc = field_doc(sym, line, item["kind"])
            parts.append("<li><code>%s</code> &mdash; %s</li>" % (esc(line), md_inline(doc)))
        parts.append("</ul>")
    if item["kind"] == "trait" and item["methods"]:
        parts.append('<ul class="api-fields">')
        for line in item["methods"]:
            leaf = re.match(r"fn\s+([A-Za-z0-9_]+)", line)
            doc = METHOD_DOCS.get(leaf.group(1), "Trait method of `%s`." % sym) if leaf else "Trait method."
            parts.append("<li><code>%s</code> &mdash; %s</li>" % (esc(line), md_inline(doc)))
        parts.append("</ul>")
    if item.get("derive"):
        parts.append('<p class="api-item__derive">derive: %s</p>' % esc(" ".join(item["derive"])))
    parts.append("</article>")
    return "\n".join(parts)


def render_package(pkg, items, docs):
    name, _, short, desc = pkg
    functions = [it for it in items if it["kind"] in ("function", "let", "item")]
    errors = [it for it in items if it["kind"] == "suberror"]
    types = [it for it in items if it["kind"] in ("struct", "enum", "type")]
    traits = [it for it in items if it["kind"] == "trait"]
    type_map = {}
    for it in errors + types + traits:
        it["attached"] = []
        type_map[it["symbol"]] = it
    loose = []
    for it in items:
        if it["kind"] in ("method", "impl"):
            owner = it.get("owner")
            if owner and owner in type_map:
                type_map[owner]["attached"].append(it)
            else:
                loose.append(it)
    sections = [("Values", functions), ("Errors", errors), ("Types and methods", types), ("Traits", traits)]
    rendered = []
    count = 0
    for label, group in sections:
        if not group:
            continue
        rendered.append('<h3 class="api-group">%s</h3>' % esc(label))
        for it in group:
            rendered.append(render_item(it, docs))
            count += 1
            for extra in it.get("attached", []):
                rendered.append(render_item(extra, docs))
                count += 1
    for it in loose:
        rendered.append(render_item(it, docs))
        count += 1
    out = []
    out.append('<section class="api-pkg" id="pkg-%s" data-pkg="%s">' % (short, esc(name)))
    out.append('<div class="api-pkg__head">')
    out.append('<span class="path">package %s</span>' % esc(name))
    out.append("<h2>%s</h2>" % esc("moonml (root)" if short == "moonml" else short))
    out.append("<p>%s</p>" % md_inline(desc))
    out.append("</div>")
    out.extend(rendered)
    out.append("</section>")
    return "\n".join(out), count, short


FAVICON = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1024 1024' fill='none'%3E%3Cdefs%3E%3ClinearGradient id='ml-g' x1='90' y1='934' x2='934' y2='90' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0' stop-color='%233f6bf5'/%3E%3Cstop offset='.55' stop-color='%232f8fdc'/%3E%3Cstop offset='1' stop-color='%2325b3a0'/%3E%3C/linearGradient%3E%3C/defs%3E%3Cpath d='M249.709714 615.424a146.285714 146.285714 0 1 1 29.915429-43.227429l172.178286 172.178286c10.752-4.900571 22.235429-8.484571 34.230857-10.678857V290.377143a146.285714 146.285714 0 1 1 146.066285-60.489143l162.084572 162.084571a146.285714 146.285714 0 1 1-36.571429 36.571429L595.529143 266.386286a145.554286 145.554286 0 0 1-57.782857 23.917714v443.392a146.285714 146.285714 0 1 1-129.170286 40.594286L249.709714 615.424zM512 219.428571a73.142857 73.142857 0 1 0 0-146.285714 73.142857 73.142857 0 0 0 0 146.285714z m365.714286 365.714286a73.142857 73.142857 0 1 0 0-146.285714 73.142857 73.142857 0 0 0 0 146.285714z m-365.714286 365.714286a73.142857 73.142857 0 1 0 0-146.285714 73.142857 73.142857 0 0 0 0 146.285714zM146.285714 585.142857a73.142857 73.142857 0 1 0 0-146.285714 73.142857 73.142857 0 1 0 0 146.285714z' fill='url(%23ml-g)'/%3E%3C/svg%3E"

HEADER = """<header class="site-header">
  <div class="mast-top">
    <div class="mast-inner mast-top__row">
      <a class="brand" href="index.html" aria-label="moonml overview">
        <img src="assets/logo.svg" alt="" width="20" height="20" data-logo>
        <span>moonml</span>
      </a>
      <span class="mast-meta">v<!--gen:version-->0.3.2<!--/gen--> &middot; wasm &middot; wasm-gc &middot; js &middot; native</span>
      <div class="tools">
        <button class="toolbtn" id="theme-button" type="button" aria-label="Theme: System (click for Light)">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><circle cx="10" cy="10" r="6.5"/><path d="M10 3.5a6.5 6.5 0 0 0 0 13z" fill="currentColor" stroke="none"/></svg>
          <span class="toolbtn__label" data-theme-label>System</span>
        </button>
        <button class="toolbtn" id="lang-button" type="button" aria-label="Switch to Chinese">
          <span class="toolbtn__label" data-lang-label>EN</span>
        </button>
        <a class="repo-link" href="https://github.com/moonbitstack/moonml" target="_blank" rel="noopener" aria-label="GitHub repository">
          <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 .2a8 8 0 0 0-2.5 15.6c.4.1.5-.2.5-.4v-1.5c-2.2.5-2.7-1-2.7-1-.4-.9-.9-1.1-.9-1.1-.7-.5.1-.5.1-.5.8.1 1.2.8 1.2.8.7 1.2 1.9.9 2.3.7.1-.5.3-.9.5-1.1-1.8-.2-3.6-.9-3.6-4a3.1 3.1 0 0 1 .8-2.1c-.1-.2-.4-1 .1-2.1 0 0 .7-.2 2.2.8a7.6 7.6 0 0 1 4 0c1.5-1 2.2-.8 2.2-.8.4 1.1.2 1.9.1 2.1.5.6.8 1.3.8 2.1 0 3.1-1.9 3.8-3.6 4 .3.3.6.8.6 1.6v2.3c0 .2.1.5.5.4A8 8 0 0 0 8 .2z"/></svg>
          <span>GitHub</span>
        </a>
      </div>
    </div>
  </div>
  <div class="mast-nav">
    <nav class="mast-inner mainnav" aria-label="Primary">
      <a href="index.html"><span data-en="Overview" data-zh="概览">Overview</span></a>
      <a href="guide.html"><span data-en="Guide" data-zh="指南">Guide</span></a>
      <a href="api.html" aria-current="page"><span data-en="Reference" data-zh="参考">Reference</span></a>
      <a href="playground.html"><span data-en="Playground" data-zh="演练场">Playground</span></a>
    </nav>
  </div>
</header>"""

FOOTER = """<footer class="site-footer">
  <div class="foot">
    <div>
      <a class="brand" href="index.html"><img src="assets/logo.svg" alt="" width="24" height="24" data-logo><span>moonml</span></a>
      <p>Classical machine learning for MoonBit: linear and kernel models, trees, boosting, neighbors, clustering, conformal intervals, survival and AutoML.</p>
    </div>
    <div>
      <h4>Pages</h4>
      <a href="index.html">Overview</a>
      <a href="guide.html">Progressive guide</a>
      <a href="api.html">API reference</a>
      <a href="playground.html">Playground</a>
    </div>
    <div>
      <h4>Package</h4>
      <a href="https://github.com/moonbitstack/moonml" target="_blank" rel="noopener">github.com/moonbitstack/moonml</a>
      <a href="https://mooncakes.io/docs/moonbitstack/moonml" target="_blank" rel="noopener">mooncakes.io package</a>
    </div>
  </div>
  <div class="end">
    <span>moonml &middot; <!--gen:version-->0.1.2<!--/gen--></span>
    <span>wasm &middot; wasm-gc &middot; js &middot; native</span>
  </div>
</footer>"""

def page_intro(pkg_count, item_count, nav, body):
    tpl = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>moonml &mdash; API reference</title>
<meta name="description" content="Complete API reference for moonml: every public type, function, method and trait across all packages.">
<meta name="theme-color" content="#fbfcfe" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0c1017" media="(prefers-color-scheme: dark)">
<link rel="icon" href="__FAVICON__">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:ital,wght@0,300;0,400;0,500;0,600;1,300&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/theme.css">
<script src="assets/site.js" defer></script>
</head>
<body id="top">
<a class="skip" href="#main">Skip to content</a>
__HEADER__

<main id="main">
  <div class="wrap">
    <header class="page-head">
      <p class="kicker"><i>&mdash;</i>API reference</p>
      <h1>Every public declaration, in one place.</h1>
      <p>Complete public interface across all <!--gen:packages-->__PKG_COUNT__<!--/gen--> packages (<!--gen:api_items-->__ITEM_COUNT__<!--/gen--> declarations) &mdash; types, traits, methods, errors, and functions.</p>
    </header>
    <div class="api-layout">
      <aside class="api-side" aria-label="API navigation">
        <div class="api-search-wrap">
          <input class="api-search" id="api-search" type="search" placeholder="Filter API&hellip;" aria-label="Filter API" autocomplete="off" spellcheck="false">
          <span class="api-kbd" aria-hidden="true">/</span>
        </div>
        <p class="api-count" id="api-shown">__ITEM_COUNT__ / __ITEM_COUNT__</p>
        <p class="side-label">Packages</p>
        <nav class="api-nav">
__NAV__
        </nav>
      </aside>
      <div class="api-main">
__BODY__
        <p class="api-empty" id="api-empty">No public entry matches this filter.</p>
      </div>
    </div>
  </div>
</main>

__FOOTER__
<script src="assets/api.js" defer></script>
</body>
</html>
"""
    return (tpl.replace("__FAVICON__", FAVICON)
        .replace("__HEADER__", HEADER)
        .replace("__FOOTER__", FOOTER)
        .replace("__PKG_COUNT__", str(pkg_count))
        .replace("__ITEM_COUNT__", str(item_count))
        .replace("__NAV__", nav)
        .replace("__BODY__", body))


def fill_markers(values):
    for page in ("index.html", "guide.html", "api.html", "playground.html"):
        path = DOCS / page
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for key, value in values.items():
            text = re.sub(r"(<!--gen:%s-->)[^<]*(<!--/gen-->)" % re.escape(key), r"\g<1>%s\g<2>" % value, text)
        path.write_text(text, encoding="utf-8", newline="\n")


def main():
    mod_text = (ROOT / "moon.mod").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', mod_text, re.M).group(1)
    all_packages = []
    total_items = 0
    models = 0
    strategies = 4
    for pkg in PACKAGES:
        name, directory, short, desc = pkg
        docs = collect_source_docs(directory)
        mbti_path = directory / "pkg.generated.mbti"
        items = parse_mbti(mbti_path.read_text(encoding="utf-8"), short)
        if short in MODEL_PACKAGES:
            models += len([it for it in items if it["kind"] == "struct" and it["symbol"] not in MODEL_EXCLUDE])
        if short == "gbdt":
            for it in items:
                if it["kind"] == "enum" and it["symbol"] == "BoostStrategy":
                    strategies = len(it["fields"])
        rendered, count, short = render_package(pkg, items, docs)
        all_packages.append((pkg, rendered, count))
        total_items += count
    nav_lines = []
    for pkg, rendered, count in all_packages:
        nav_lines.append('          <a href="#pkg-%s">%s <span>%d</span></a>' % (pkg[2], esc(pkg[0]), count))
    body = "\n".join(rendered for _, rendered, _ in all_packages)
    pkg_count = len(PACKAGES)
    html_text = page_intro(pkg_count, total_items, "\n".join(nav_lines), body)
    (DOCS / "api.html").write_text(html_text, encoding="utf-8", newline="\n")
    fill_markers({
        "version": version,
        "packages": str(pkg_count),
        "models": str(models),
        "strategies": str(strategies),
        "targets": "4",
        "api_items": str(total_items),
    })
    print("wrote docs/api.html: %d packages, %d API entries, %d models, %d strategies" % (pkg_count, total_items, models, strategies))


if __name__ == "__main__":
    sys.exit(main())
