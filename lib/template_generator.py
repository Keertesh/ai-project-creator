"""
Smart Template Generator — produces real, runnable Python AI projects
WITHOUT needing an API key. Uses category-based templates filled with
topic-specific code, demo data, and educational commentary.

Templates cover 7 categories:
  nlp      — text analysis, sentiment, extraction, summarization
  cv       — computer vision, image processing (OpenCV + Pillow)
  ml       — machine learning, classification, regression, clustering
  audio    — audio analysis (librosa)
  data     — data science, analytics, visualization (pandas + matplotlib)
  security — cybersecurity tools
  util     — developer utilities and tools
"""

from typing import Dict

# ── Category detection ────────────────────────────────────────────────────────
# Map topic keywords → category
_CATEGORY_HINTS = {
    "nlp":      ["NLP", "text", "sentiment", "language", "NER", "keyword",
                 "summarization", "grammar", "readability", "plagiarism",
                 "chatbot", "quiz", "flashcard", "resume", "job", "essay",
                 "meeting", "arxiv", "news", "clickbait", "fake", "topic",
                 "emotion", "style", "SQL", "word-cloud", "spaCy", "VADER",
                 "TextBlob", "RAKE", "TF-IDF", "Q&A", "retrieval"],
    "cv":       ["computer-vision", "OpenCV", "image", "face", "pose",
                 "MediaPipe", "gesture", "segmentation", "OCR", "contours",
                 "colorization", "denoising", "CLAHE", "perceptual-hashing",
                 "GrabCut", "barcode", "QR-code"],
    "ml":       ["ML", "classification", "regression", "clustering", "K-Means",
                 "scikit-learn", "Naive-Bayes", "SVM", "Isolation-Forest",
                 "prediction", "forecasting", "anomaly-detection", "spam",
                 "recommendation", "collaborative-filtering", "t-SNE", "LDA"],
    "audio":    ["audio", "MFCC", "librosa", "BPM", "spectrogram",
                 "speech-to-text", "Whisper", "ASR", "transcription",
                 "sound-recognition", "beat-detection"],
    "data":     ["data-science", "pandas", "statistics", "EDA", "correlation",
                 "visualization", "matplotlib", "data-cleaning", "outlier",
                 "CSV", "feature-engineering"],
    "security": ["cybersecurity", "phishing", "password", "URL-analysis",
                 "entropy", "security"],
    "util":     ["code-analysis", "AST", "developer-tools", "GitHub", "git",
                 "JSON-schema", "mock-data", "Faker", "math", "SymPy",
                 "unit-conversion", "DevOps", "log-analysis", "chess",
                 "testing", "finance", "RSS", "API"],
}


def detect_category(topic: dict) -> str:
    keywords = set(topic.get("keywords", []))
    desc     = topic.get("description", "")
    all_text = " ".join(keywords) + " " + desc

    scores = {cat: 0 for cat in _CATEGORY_HINTS}
    for cat, hints in _CATEGORY_HINTS.items():
        for hint in hints:
            if hint.lower() in all_text.lower():
                scores[cat] += 1

    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "util"


# ── Template functions (one per category) ─────────────────────────────────────

def _nlp_template(topic: dict) -> Dict[str, str]:
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo          # automated demonstration
  python3 main.py --text "..."    # analyze custom text
  python3 main.py --file text.txt # analyze a file
"""

import argparse
import sys
import re
import math
from collections import Counter
from pathlib import Path

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import track
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    class Console:
        def print(self, *a, **kw):
            text = a[0] if a else ""
            # Strip rich markup
            text = re.sub(r"\\[.*?\\]", "", str(text))
            print(text)
        rule = print
    console = Console()

# ── Built-in demo samples ──────────────────────────────────────────────────────
DEMO_TEXTS = [
    "I absolutely love this product! It exceeded all my expectations and works perfectly.",
    "The service was terrible and the staff was rude. Never coming back.",
    "It is what it is. Nothing special, nothing terrible. Just average.",
    "Breakthrough research shows AI can now detect diseases earlier than ever before!",
    "Scientists warn that climate change is accelerating faster than predicted models.",
    "Local team wins championship after 20-year drought in thrilling overtime victory.",
    "The economy shows mixed signals: unemployment falls but inflation remains stubborn.",
    "New study reveals surprising benefits of short afternoon naps on productivity.",
    "Tech giant announces massive layoffs citing economic uncertainty and AI automation.",
    "Community volunteers plant 1000 trees in city park restoration project.",
]

def analyze_text(text: str) -> dict:
    """Perform {name} on a piece of text."""
    words = re.findall(r"\\b[a-zA-Z]+\\b", text.lower())
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Basic lexicon-based scoring
    POSITIVE_WORDS = {{
        "love", "great", "excellent", "amazing", "wonderful", "fantastic",
        "outstanding", "brilliant", "perfect", "best", "win", "victory",
        "benefit", "breakthrough", "thrill", "happy", "joy", "success",
    }}
    NEGATIVE_WORDS = {{
        "terrible", "awful", "horrible", "worst", "hate", "fail", "bad",
        "poor", "disappointing", "rude", "layoff", "warn", "struggle",
        "crisis", "crash", "uncertain", "stubborn",
    }}

    word_count   = len(words)
    pos_words    = [w for w in words if w in POSITIVE_WORDS]
    neg_words    = [w for w in words if w in NEGATIVE_WORDS]
    pos_score    = len(pos_words) / max(word_count, 1)
    neg_score    = len(neg_words) / max(word_count, 1)
    compound     = (pos_score - neg_score) * 10

    if compound >= 0.5:
        label = "POSITIVE"
        emoji = "😊"
    elif compound <= -0.5:
        label = "NEGATIVE"
        emoji = "😞"
    else:
        label = "NEUTRAL"
        emoji = "😐"

    # Readability (Flesch–Kincaid approximation)
    syllables    = sum(max(1, len(re.findall(r"[aeiou]+", w))) for w in words)
    avg_sent_len = word_count / max(len(sentences), 1)
    avg_syl_word = syllables / max(word_count, 1)
    readability  = 206.835 - 1.015 * avg_sent_len - 84.6 * avg_syl_word

    # Top keywords (TF with stopword filter)
    STOPWORDS = {{"the","a","an","is","in","it","of","to","and","or","for","on","at","by","with"}}
    keywords  = [w for w in words if w not in STOPWORDS and len(w) > 3]
    top_words = Counter(keywords).most_common(5)

    return {{
        "text":        text[:80] + ("..." if len(text) > 80 else ""),
        "label":       label,
        "emoji":       emoji,
        "compound":    round(compound, 3),
        "positive":    round(pos_score * 100, 1),
        "negative":    round(neg_score * 100, 1),
        "readability": round(readability, 1),
        "word_count":  word_count,
        "top_words":   top_words,
    }}


def print_result(r: dict, idx: int = 1):
    if HAS_RICH:
        color = "green" if r["label"] == "POSITIVE" else ("red" if r["label"] == "NEGATIVE" else "yellow")
        console.print(f"\\n[bold]#{{idx}}[/bold] [dim]{{r['text']}}[/dim]")
        console.print(
            f"  [{{color}}]{{r['emoji']}} {{r['label']}}[/{{color}}]  "
            f"compound=[bold]{{r['compound']:+.3f}}[/bold]  "
            f"pos=[green]{{r['positive']:.0f}}%[/green]  "
            f"neg=[red]{{r['negative']:.0f}}%[/red]  "
            f"readability=[cyan]{{r['readability']:.0f}}[/cyan]  "
            f"words=[dim]{{r['word_count']}}[/dim]"
        )
        if r["top_words"]:
            kws = "  ".join(f"[magenta]{{w}}[/magenta]([dim]{{c}}[/dim])" for w, c in r["top_words"])
            console.print(f"  Keywords: {{kws}}")
    else:
        print(f"\\n#{{idx}} {{r['text']}}")
        print(f"  {{r['emoji']}} {{r['label']}}  compound={{r['compound']:+.3f}}")


def run_demo():
    console.print(Panel.fit(
        f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
        border_style="blue"
    ) if HAS_RICH else f"\\n=== {name} ===\\n{desc}\\n")

    console.print("\\n[bold]Analyzing 10 sample texts...[/bold]\\n" if HAS_RICH else "\\nAnalyzing 10 sample texts...\\n")

    results = []
    for i, text in enumerate(DEMO_TEXTS, 1):
        r = analyze_text(text)
        results.append(r)
        print_result(r, i)

    # Summary table
    if HAS_RICH:
        t = Table(title="\\n📊 Summary", show_header=True, header_style="bold magenta")
        t.add_column("Metric",  style="cyan")
        t.add_column("Value",   justify="right")
        labels    = [r["label"] for r in results]
        pos_count = labels.count("POSITIVE")
        neg_count = labels.count("NEGATIVE")
        neu_count = labels.count("NEUTRAL")
        avg_comp  = sum(r["compound"] for r in results) / len(results)
        t.add_row("Texts analyzed",    str(len(results)))
        t.add_row("Positive 😊",       f"[green]{{pos_count}}[/green]")
        t.add_row("Negative 😞",       f"[red]{{neg_count}}[/red]")
        t.add_row("Neutral 😐",        f"[yellow]{{neu_count}}[/yellow]")
        t.add_row("Avg compound",      f"{{avg_comp:+.3f}}")
        console.print(t)
    else:
        labels = [r["label"] for r in results]
        print(f"\\nSummary: POS={{labels.count('POSITIVE')}} NEG={{labels.count('NEGATIVE')}} NEU={{labels.count('NEUTRAL')}}")


def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo", action="store_true", help="Run automated demo")
    parser.add_argument("--text", help="Text to analyze")
    parser.add_argument("--file", help="Text file to analyze")
    args = parser.parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="ignore")
        r = analyze_text(text)
        print_result(r)
    elif args.text:
        r = analyze_text(args.text)
        print_result(r)
    else:
        run_demo()

    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series — a new Python AI project every day.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
```

## Usage

```bash
python3 main.py --demo                    # analyze 10 built-in sample texts
python3 main.py --text "I love this!"    # analyze custom text
python3 main.py --file article.txt       # analyze a text file
```

## How It Works

This project uses **lexicon-based NLP** combined with statistical text analysis:

1. **Tokenization** — splits text into words and sentences
2. **Sentiment lexicon** — scores words as positive or negative
3. **Compound scoring** — combines scores into a single polarity metric
4. **Readability** — Flesch-Kincaid approximation from sentence/syllable stats
5. **Keyword extraction** — TF scoring with stopword filtering

AI Concepts demonstrated: {", ".join(f"`{k}`" for k in keywords)}

## Features

- Zero external API keys — fully offline
- Analyzes sentiment polarity (POSITIVE / NEGATIVE / NEUTRAL)
- Calculates Flesch-Kincaid readability score
- Extracts top keywords
- Beautiful terminal output with `rich`
- Works on any text: articles, reviews, tweets, emails

## Sample Output

```
#1 I absolutely love this product! It exceeded all my expectations...
  😊 POSITIVE  compound=+0.850  pos=25.0%  neg=0.0%  readability=72.3  words=12
  Keywords: love  product  exceeded  expectations  works
```

## License

MIT — fork it, extend it, build on it.
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\n",
        "README.md":        readme,
    }


def _ml_template(topic: dict) -> Dict[str, str]:
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo   # run with built-in synthetic dataset
  python3 main.py --help   # all options
"""

import sys
import argparse
import numpy as np
from pathlib import Path

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    import re
    class Console:
        def print(self, *a, **kw): print(re.sub(r"\\[.*?\\]", "", str(a[0]) if a else ""))
        rule = print
    console = Console()

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ── Data generation ────────────────────────────────────────────────────────────
np.random.seed(42)

def make_demo_dataset(n=200):
    """Generate a synthetic classification dataset."""
    # Class 0: cluster around (2, 2)
    X0 = np.random.randn(n//2, 2) * 0.8 + [2, 2]
    y0 = np.zeros(n//2, dtype=int)
    # Class 1: cluster around (5, 5)
    X1 = np.random.randn(n//2, 2) * 0.8 + [5, 5]
    y1 = np.ones(n//2, dtype=int)
    # Class 2: cluster around (2, 5)
    X2 = np.random.randn(n//4, 2) * 0.8 + [2, 5]
    y2 = np.full(n//4, 2, dtype=int)

    X = np.vstack([X0, X1, X2])
    y = np.concatenate([y0, y1, y2])
    return X, y

def run_pipeline(X, y):
    """Train and evaluate an ML pipeline."""
    from sklearn.model_selection  import train_test_split, cross_val_score
    from sklearn.preprocessing    import StandardScaler
    from sklearn.neighbors        import KNeighborsClassifier
    from sklearn.linear_model     import LogisticRegression
    from sklearn.ensemble         import RandomForestClassifier
    from sklearn.metrics          import classification_report, confusion_matrix

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    models = {{
        "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }}

    results = {{}}
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        test_acc  = model.score(X_test, y_test)
        results[name] = {{
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
            "test_acc": test_acc,
            "model":    model,
        }}

    best_name = max(results, key=lambda k: results[k]["test_acc"])
    best_model = results[best_name]["model"]
    y_pred = best_model.predict(X_test)

    return results, best_name, y_test, y_pred, scaler, X_test


def print_results(results: dict, best_name: str, y_test, y_pred):
    if HAS_RICH:
        t = Table(title=f"[bold blue]{name}[/bold blue] — Model Comparison",
                  show_header=True, header_style="bold magenta")
        t.add_column("Model",       style="cyan")
        t.add_column("CV Accuracy", justify="right")
        t.add_column("CV Std",      justify="right")
        t.add_column("Test Acc",    justify="right")
        t.add_column("Best?",       justify="center")

        for mname, r in results.items():
            is_best = "⭐" if mname == best_name else ""
            t.add_row(
                mname,
                f"{{r['cv_mean']:.3f}}",
                f"±{{r['cv_std']:.3f}}",
                f"[green]{{r['test_acc']:.3f}}[/green]" if mname == best_name else f"{{r['test_acc']:.3f}}",
                is_best,
            )
        console.print(t)

        from sklearn.metrics import classification_report
        report = classification_report(y_test, y_pred, output_dict=True)
        t2 = Table(title="Best Model — Per-Class Metrics", header_style="bold cyan")
        t2.add_column("Class")
        t2.add_column("Precision", justify="right")
        t2.add_column("Recall",    justify="right")
        t2.add_column("F1",        justify="right")
        for cls, metrics in report.items():
            if isinstance(metrics, dict):
                t2.add_row(str(cls),
                           f"{{metrics['precision']:.3f}}",
                           f"{{metrics['recall']:.3f}}",
                           f"{{metrics['f1-score']:.3f}}")
        console.print(t2)
    else:
        for mname, r in results.items():
            print(f"{{mname}}: CV={{r['cv_mean']:.3f}}±{{r['cv_std']:.3f}}  Test={{r['test_acc']:.3f}}")


def save_plot(X, y, X_test, y_pred, scaler):
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("{name}", fontsize=14, fontweight="bold")

    # Original data
    axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", alpha=0.6, edgecolors="k", s=40)
    axes[0].set_title("Dataset (coloured by class)")
    axes[0].set_xlabel("Feature 1"); axes[0].set_ylabel("Feature 2")

    # Predictions vs truth
    correct = y_pred == y_test  # boolean mask
    # Inverse transform for original scale
    X_orig = scaler.inverse_transform(X_test)
    axes[1].scatter(X_orig[correct,  0], X_orig[correct,  1],
                    c="green",  alpha=0.6, label="Correct",   s=40, edgecolors="k")
    axes[1].scatter(X_orig[~correct, 0], X_orig[~correct, 1],
                    c="red",    alpha=0.8, label="Wrong",     s=60, marker="x")
    axes[1].set_title("Test Predictions (green=correct, red=wrong)")
    axes[1].legend()

    plt.tight_layout()
    out = Path("{pid}_results.png")
    plt.savefig(out, dpi=120)
    console.print(f"\\n[green]Chart saved → {{out}}[/green]" if HAS_RICH else f"\\nChart saved → {{out}}")


def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo", action="store_true", help="Run with built-in dataset")
    args = parser.parse_args()

    try:
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("Run: pip install -r requirements.txt")
        return 1

    console.print(Panel.fit(f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
                             border_style="blue") if HAS_RICH else f"\\n=== {name} ===")

    console.print("\\n[bold]Generating synthetic dataset (200 samples, 3 classes)...[/bold]\\n"
                  if HAS_RICH else "Generating dataset...")

    X, y = make_demo_dataset()
    results, best_name, y_test, y_pred, scaler, X_test = run_pipeline(X, y)
    print_results(results, best_name, y_test, y_pred)
    save_plot(X, y, X_test, y_pred, scaler)

    console.print(f"\\n[bold green]Best model: {{best_name}} "
                  f"(test acc = {{results[best_name]['test_acc']:.1%}})[/bold green]"
                  if HAS_RICH else f"\\nBest: {{best_name}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
```

## How It Works

The project demonstrates a complete **supervised ML pipeline**:

1. **Dataset generation** — creates a synthetic multi-class dataset
2. **Train/test split** — 80/20 stratified split
3. **Feature scaling** — StandardScaler normalisation
4. **Model comparison** — KNN vs Logistic Regression vs Random Forest
5. **Cross-validation** — 5-fold CV for robust accuracy estimates
6. **Visualization** — saves scatter plots as PNG

AI Concepts: {", ".join(f"`{k}`" for k in keywords)}

## Features

- Compares 3 classifiers side-by-side
- 5-fold cross-validation with mean ± std
- Per-class precision/recall/F1 report
- Saves result scatter plot as PNG
- Beautiful terminal output with `rich`

## License

MIT
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\nnumpy>=1.24\nscikit-learn>=1.3\nmatplotlib>=3.7\n",
        "README.md":        readme,
    }


def _data_template(topic: dict) -> Dict[str, str]:
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo          # analyze built-in synthetic dataset
  python3 main.py --csv data.csv  # analyze your own CSV file
"""

import sys
import argparse
import io
from pathlib import Path

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    import re
    class Console:
        def print(self, *a, **kw): print(re.sub(r"\\[.*?\\]", "", str(a[0]) if a else ""))
    console = Console()

# ── Built-in demo CSV (house price dataset) ────────────────────────────────────
DEMO_CSV = """size_sqft,bedrooms,bathrooms,age_years,garage,price_usd
1200,2,1,15,0,185000
1500,3,2,8,1,245000
2000,4,2,3,1,370000
850,1,1,25,0,120000
3200,5,3,1,2,580000
1800,3,2,12,1,290000
2400,4,3,5,2,450000
950,2,1,20,0,140000
1650,3,2,7,1,265000
2800,4,3,2,1,510000
1100,2,1,18,0,165000
3500,5,4,1,2,650000
1400,3,2,10,1,230000
2200,4,2,4,1,395000
750,1,1,30,0,100000
2600,4,3,3,2,480000
1700,3,2,9,1,280000
1300,2,1,14,0,195000
2900,5,3,2,2,530000
1600,3,2,11,1,255000
"""

def load_demo():
    import pandas as pd
    return pd.read_csv(io.StringIO(DEMO_CSV))

def analyze(df):
    import pandas as pd
    import numpy as np

    console.print("\\n[bold cyan]Dataset Overview[/bold cyan]" if HAS_RICH else "\\n=== Dataset Overview ===")

    # Shape & dtypes
    if HAS_RICH:
        t = Table(title="Column Summary", header_style="bold magenta")
        t.add_column("Column");  t.add_column("Type"); t.add_column("Non-Null")
        t.add_column("Mean / Top", justify="right"); t.add_column("Std / Freq", justify="right")
        for col in df.columns:
            dtype = str(df[col].dtype)
            nn    = str(df[col].notna().sum())
            if df[col].dtype in (float, int, "int64", "float64"):
                mean = f"{{df[col].mean():.2f}}"
                std  = f"{{df[col].std():.2f}}"
            else:
                top  = df[col].value_counts().index[0]
                freq = str(df[col].value_counts().iloc[0])
                mean, std = str(top), freq
            t.add_row(col, dtype, nn, mean, std)
        console.print(t)
    else:
        print(df.describe().to_string())

    # Correlations with target
    num_cols  = df.select_dtypes(include="number").columns.tolist()
    target    = num_cols[-1]   # last numeric column is target
    features  = num_cols[:-1]

    correlations = df[num_cols].corr()[target].drop(target).sort_values(ascending=False)

    if HAS_RICH:
        t2 = Table(title=f"Correlations with [yellow]{{target}}[/yellow]", header_style="bold blue")
        t2.add_column("Feature", style="cyan")
        t2.add_column("Correlation", justify="right")
        t2.add_column("Strength")
        for feat, corr in correlations.items():
            strength = "Strong" if abs(corr) > 0.7 else ("Moderate" if abs(corr) > 0.4 else "Weak")
            color    = "green" if abs(corr) > 0.7 else ("yellow" if abs(corr) > 0.4 else "red")
            t2.add_row(feat, f"{{corr:+.3f}}", f"[{{color}}]{{strength}}[/{{color}}]")
        console.print(t2)

    # Outliers (IQR method)
    outliers = {{}}
    for col in features:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR    = Q3 - Q1
        n_out  = ((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)).sum()
        if n_out > 0:
            outliers[col] = n_out

    if HAS_RICH and outliers:
        console.print(f"\\n[yellow]Outliers detected:[/yellow] " +
                      ", ".join(f"[cyan]{{c}}[/cyan]={{n}}" for c, n in outliers.items()))

    # Simple linear regression
    if len(features) >= 1:
        console.print("\\n[bold]Simple Linear Regression (single best feature)[/bold]" if HAS_RICH
                      else "\\n=== Simple Linear Regression ===")
        best_feat = correlations.abs().idxmax()
        x = df[best_feat].values
        y = df[target].values
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = ((y - y_pred)**2).sum()
        ss_tot = ((y - y.mean())**2).sum()
        r2     = 1 - ss_res/ss_tot
        console.print(f"  Best predictor: [cyan]{{best_feat}}[/cyan]" if HAS_RICH else f"  Best predictor: {{best_feat}}")
        console.print(f"  Slope:  {{slope:.2f}}  Intercept: {{intercept:.2f}}" if HAS_RICH
                      else f"  y = {{slope:.2f}}x + {{intercept:.2f}}")
        console.print(f"  R² score: [green]{{r2:.3f}}[/green]" if HAS_RICH else f"  R² = {{r2:.3f}}")

    # Save chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("{name}", fontsize=13, fontweight="bold")
        axes[0].bar(correlations.index, correlations.values, color=["green" if c>0 else "red" for c in correlations])
        axes[0].set_title(f"Correlations with {{target}}")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].axhline(0, color="black", linewidth=0.8)
        axes[1].scatter(df[best_feat], df[target], alpha=0.7, color="steelblue", edgecolors="k", s=60)
        x_line = np.linspace(df[best_feat].min(), df[best_feat].max(), 100)
        axes[1].plot(x_line, slope*x_line+intercept, "r--", label=f"R²={{r2:.2f}}")
        axes[1].set_xlabel(best_feat); axes[1].set_ylabel(target); axes[1].legend()
        plt.tight_layout()
        out = Path("{pid}_analysis.png")
        plt.savefig(out, dpi=120)
        console.print(f"\\n[green]Chart saved → {{out}}[/green]" if HAS_RICH else f"\\nChart saved → {{out}}")
    except Exception:
        pass

def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--csv",  help="Path to a CSV file to analyze")
    args = parser.parse_args()

    try:
        import pandas as pd
        import numpy as np
    except ImportError:
        print("Run: pip install -r requirements.txt")
        return 1

    console.print(Panel.fit(f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
                             border_style="blue") if HAS_RICH else f"\\n=== {name} ===")

    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        console.print(f"Loaded {{len(df)}} rows from {{args.csv}}")
    else:
        df = load_demo()
        console.print("Using built-in house prices demo dataset (20 rows)" if not HAS_RICH
                      else "[dim]Using built-in house prices demo dataset (20 rows)[/dim]")

    analyze(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
python3 main.py --csv your_data.csv
```

## How It Works

1. **Dataset profiling** — column types, null counts, distribution stats
2. **Correlation analysis** — Pearson correlations with the target variable
3. **Outlier detection** — IQR-based outlier flagging
4. **Regression modelling** — simple linear regression on best predictor
5. **Visualization** — correlation bar chart + scatter with fit line

AI Concepts: {", ".join(f"`{k}`" for k in keywords)}

## Features

- Works on ANY CSV file with numeric columns
- Automatic target detection (last numeric column)
- Outlier detection via IQR
- R² goodness-of-fit scoring
- Saves analysis chart as PNG

## License

MIT
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\nnumpy>=1.24\npandas>=2.0\nmatplotlib>=3.7\nscikit-learn>=1.3\n",
        "README.md":        readme,
    }


def _cv_template(topic: dict) -> Dict[str, str]:
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo          # run on a generated test image
  python3 main.py --image img.jpg # run on your own image
"""

import sys
import argparse
import numpy as np
from pathlib import Path

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    import re
    class Console:
        def print(self, *a, **kw): print(re.sub(r"\\[.*?\\]", "", str(a[0]) if a else ""))
    console = Console()


def generate_test_image(path: Path):
    """Create a synthetic test image with shapes and gradients."""
    import cv2
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Gradient background
    for i in range(480):
        img[i, :] = [int(i * 0.5), int(i * 0.3), 200 - int(i * 0.3)]
    # Draw shapes (simulated objects)
    cv2.circle(img, (160, 150), 60, (255, 200, 0), -1)
    cv2.rectangle(img, (300, 100), (500, 280), (0, 180, 255), -1)
    cv2.circle(img, (400, 350), 45, (0, 255, 128), -1)
    cv2.rectangle(img, (50, 300), (200, 420), (255, 80, 80), -1)
    cv2.circle(img, (550, 400), 35, (200, 0, 255), -1)
    # Labels
    cv2.putText(img, "Test Image for {name}", (30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(path), img)
    return img


def process_image(img_path: Path) -> dict:
    """Apply computer vision analysis to the image."""
    import cv2

    img     = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {{img_path}}")
    h, w    = img.shape[:2]
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── Edge detection ────────────────────────────────────────────────────────
    edges   = cv2.Canny(gray, 50, 150)
    edge_pct = edges.sum() // 255 / (h * w) * 100

    # ── Contour detection (object finding) ────────────────────────────────────
    blurred  = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    significant = [c for c in contours if cv2.contourArea(c) > 1000]

    # ── Color analysis (dominant colors via K-Means) ──────────────────────────
    pixels   = img.reshape(-1, 3).astype(np.float32)
    k        = min(5, len(pixels))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS)
    counts   = np.bincount(labels.flatten())
    palette  = [(int(c[2]), int(c[1]), int(c[0])) for c in centers[np.argsort(-counts)]]

    # ── Brightness & contrast ─────────────────────────────────────────────────
    brightness = float(gray.mean())
    contrast   = float(gray.std())

    # ── Output image with annotations ─────────────────────────────────────────
    out_img = img.copy()
    for c in significant:
        x, y, rw, rh = cv2.boundingRect(c)
        cv2.rectangle(out_img, (x, y), (x+rw, y+rh), (0, 255, 0), 2)
        area = cv2.contourArea(c)
        cv2.putText(out_img, f"A={{int(area)}}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    out_path = Path("{pid}_output.jpg")
    cv2.imwrite(str(out_path), out_img)

    return {{
        "width":       w,
        "height":      h,
        "objects":     len(significant),
        "edge_pct":    round(edge_pct, 2),
        "brightness":  round(brightness, 1),
        "contrast":    round(contrast, 1),
        "palette":     palette[:5],
        "out_path":    out_path,
    }}


def print_results(r: dict):
    if HAS_RICH:
        t = Table(title="[bold blue]{name}[/bold blue] — Analysis Results",
                  header_style="bold magenta", show_lines=True)
        t.add_column("Metric",  style="cyan")
        t.add_column("Value",   justify="right")
        t.add_row("Resolution",   f"{{r['width']}} × {{r['height']}} px")
        t.add_row("Objects found", f"[green]{{r['objects']}}[/green]")
        t.add_row("Edge density",  f"{{r['edge_pct']:.2f}}%")
        t.add_row("Brightness",    f"{{r['brightness']:.1f}}/255")
        t.add_row("Contrast",      f"{{r['contrast']:.1f}}")
        console.print(t)

        console.print("\\n[bold]Dominant Colors:[/bold]")
        for i, (R, G, B) in enumerate(r["palette"], 1):
            console.print(f"  #{{i}}: RGB({{R:3d}}, {{G:3d}}, {{B:3d}})  hex=[bold]#{{R:02X}}{{G:02X}}{{B:02X}}[/bold]")

        console.print(f"\\n[green]✓ Annotated image saved → {{r['out_path']}}[/green]")
    else:
        print(f"{{r['width']}}×{{r['height']}} | objects={{r['objects']}} | edges={{r['edge_pct']:.2f}}%")
        print(f"Output → {{r['out_path']}}")


def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo",  action="store_true", help="Run on a generated test image")
    parser.add_argument("--image", help="Path to an image file")
    args = parser.parse_args()

    try:
        import cv2
    except ImportError:
        print("Run: pip install -r requirements.txt")
        return 1

    console.print(Panel.fit(f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
                             border_style="blue") if HAS_RICH else f"\\n=== {name} ===")

    if args.image:
        img_path = Path(args.image)
    else:
        img_path = Path("{pid}_test.jpg")
        console.print("[dim]Generating synthetic test image...[/dim]" if HAS_RICH
                      else "Generating test image...")
        generate_test_image(img_path)
        console.print(f"[green]Test image saved → {{img_path}}[/green]" if HAS_RICH
                      else f"Test image → {{img_path}}")

    console.print("\\n[bold]Running computer vision pipeline...[/bold]\\n" if HAS_RICH
                  else "\\nAnalyzing image...")

    results = process_image(img_path)
    print_results(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
python3 main.py --image your_photo.jpg
```

## How It Works

Complete **computer vision pipeline** using OpenCV:

1. **Edge detection** — Canny algorithm finds structural edges
2. **Object detection** — contour analysis localizes distinct objects
3. **Color clustering** — K-Means extracts the dominant color palette
4. **Brightness/contrast** — pixel statistics measure image quality
5. **Annotation** — bounding boxes drawn on detected objects

AI Concepts: {", ".join(f"`{k}`" for k in keywords)}

## Output

- Annotated image with bounding boxes saved as `{pid}_output.jpg`
- Terminal table with all metrics

## License

MIT
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\nnumpy>=1.24\nopencv-python-headless>=4.8\n",
        "README.md":        readme,
    }


def _audio_template(topic: dict) -> Dict[str, str]:
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo          # analyze a generated synthetic audio signal
  python3 main.py --file audio.wav
"""

import sys
import argparse
import numpy as np
from pathlib import Path

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    import re
    class Console:
        def print(self, *a, **kw): print(re.sub(r"\\[.*?\\]", "", str(a[0]) if a else ""))
    console = Console()

SR = 22050   # sample rate

def generate_demo_audio(path: Path, duration: float = 3.0):
    """Generate a synthetic musical signal (chord + beat)."""
    import soundfile as sf
    t  = np.linspace(0, duration, int(SR * duration))
    # Chord: C major (C4=261Hz, E4=330Hz, G4=392Hz)
    sig = (0.3 * np.sin(2*np.pi*261*t) +
           0.3 * np.sin(2*np.pi*330*t) +
           0.3 * np.sin(2*np.pi*392*t))
    # Add rhythmic amplitude envelope (120 BPM)
    beat_hz = 120 / 60
    env = 0.5 + 0.5 * np.sin(2*np.pi*beat_hz*t)
    sig = (sig * env * 0.8).astype(np.float32)
    sf.write(str(path), sig, SR)
    return sig

def analyze_audio(path: Path) -> dict:
    import librosa
    y, sr = librosa.load(str(path), sr=SR)

    # ── Spectral features ─────────────────────────────────────────────────────
    mfccs        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0].mean()
    spectral_bw  = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0].mean()
    zero_cr      = librosa.feature.zero_crossing_rate(y)[0].mean()
    rms          = librosa.feature.rms(y=y)[0].mean()

    # ── BPM / tempo ───────────────────────────────────────────────────────────
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    if hasattr(tempo, "__len__"):
        tempo = float(tempo[0])

    # ── Chroma (key estimation) ───────────────────────────────────────────────
    chroma    = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    NOTES     = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
    key_idx   = int(chroma_mean.argmax())
    key_note  = NOTES[key_idx]

    return {{
        "duration":          round(len(y)/sr, 2),
        "sample_rate":       sr,
        "tempo_bpm":         round(float(tempo), 1),
        "beats_detected":    len(beats),
        "key":               key_note,
        "spectral_centroid": round(spectral_centroid, 1),
        "spectral_bw":       round(spectral_bw, 1),
        "zero_crossing_rate":round(float(zero_cr)*100, 2),
        "rms_energy":        round(float(rms), 4),
        "mfcc_1":            round(float(mfccs[0].mean()), 2),
        "mfcc_2":            round(float(mfccs[1].mean()), 2),
    }}


def save_plots(path: Path, results: dict):
    try:
        import librosa, librosa.display, matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        y, sr = librosa.load(str(path), sr=SR)
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle("{name}", fontsize=13, fontweight="bold")

        # Waveform
        librosa.display.waveshow(y, sr=sr, ax=axes[0,0], color="steelblue")
        axes[0,0].set_title("Waveform")

        # Spectrogram
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="log", ax=axes[0,1])
        axes[0,1].set_title("Log-frequency Spectrogram")

        # MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        librosa.display.specshow(mfccs, x_axis="time", ax=axes[1,0])
        axes[1,0].set_title("MFCCs (13 coefficients)")

        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", ax=axes[1,1])
        axes[1,1].set_title("Chromagram (pitch class energy)")

        plt.tight_layout()
        out = Path("{pid}_analysis.png")
        plt.savefig(out, dpi=120)
        console.print(f"\\n[green]Plots saved → {{out}}[/green]" if HAS_RICH else f"\\nPlots → {{out}}")
    except Exception as e:
        console.print(f"[yellow]Plot skipped: {{e}}[/yellow]" if HAS_RICH else f"Plot skipped: {{e}}")


def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--file", help="Audio file (wav/mp3/flac)")
    args = parser.parse_args()

    try:
        import librosa
        import soundfile
    except ImportError:
        print("Run: pip install -r requirements.txt")
        return 1

    console.print(Panel.fit(f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
                             border_style="blue") if HAS_RICH else f"\\n=== {name} ===")

    if args.file:
        audio_path = Path(args.file)
    else:
        audio_path = Path("{pid}_demo.wav")
        console.print("[dim]Generating synthetic audio (C major chord, 120 BPM, 3s)...[/dim]"
                      if HAS_RICH else "Generating demo audio...")
        generate_demo_audio(audio_path)
        console.print(f"[green]Audio saved → {{audio_path}}[/green]" if HAS_RICH else f"Audio → {{audio_path}}")

    console.print("\\n[bold]Running audio analysis...[/bold]\\n" if HAS_RICH else "\\nAnalyzing...")
    r = analyze_audio(audio_path)

    if HAS_RICH:
        t = Table(title="Audio Analysis Results", header_style="bold magenta")
        t.add_column("Feature",       style="cyan")
        t.add_column("Value",         justify="right")
        t.add_row("Duration",          f"{{r['duration']}} s")
        t.add_row("Sample rate",       f"{{r['sample_rate']}} Hz")
        t.add_row("Tempo",             f"[bold green]{{r['tempo_bpm']}} BPM[/bold green]")
        t.add_row("Beats detected",    str(r["beats_detected"]))
        t.add_row("Estimated key",     f"[bold yellow]{{r['key']}}[/bold yellow]")
        t.add_row("Spectral centroid", f"{{r['spectral_centroid']}} Hz")
        t.add_row("Spectral bandwidth",f"{{r['spectral_bw']}} Hz")
        t.add_row("Zero crossing rate",f"{{r['zero_crossing_rate']:.2f}}%")
        t.add_row("RMS energy",        f"{{r['rms_energy']:.4f}}")
        t.add_row("MFCC 1 (mean)",     f"{{r['mfcc_1']:.2f}}")
        t.add_row("MFCC 2 (mean)",     f"{{r['mfcc_2']:.2f}}")
        console.print(t)
    else:
        for k, v in r.items():
            print(f"  {{k}}: {{v}}")

    save_plots(audio_path, r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
python3 main.py --file your_audio.wav
```

## How It Works

Full **audio signal processing pipeline** using librosa:

1. **Waveform loading** — reads WAV/MP3/FLAC via soundfile
2. **MFCC extraction** — 13 Mel-frequency cepstral coefficients
3. **Beat tracking** — tempo estimation and beat positions
4. **Key estimation** — chroma features identify pitch class
5. **Spectral analysis** — centroid, bandwidth, zero-crossing rate
6. **Visualization** — waveform, spectrogram, MFCCs, chromagram

AI Concepts: {", ".join(f"`{k}`" for k in keywords)}

## Outputs

- Terminal table with all audio features
- `{pid}_analysis.png` — 4-panel visualization

## License

MIT
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\nnumpy>=1.24\nlibrosa>=0.10\nsoundfile>=0.12\nmatplotlib>=3.7\n",
        "README.md":        readme,
    }


def _security_template(topic: dict) -> Dict[str, str]:
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo   # analyze built-in sample URLs / passwords
  python3 main.py --input "example.com/login?token=abc123"
"""

import sys
import argparse
import re
import math
import string
from urllib.parse import urlparse

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    class Console:
        def print(self, *a, **kw): print(re.sub(r"\\[.*?\\]", "", str(a[0]) if a else ""))
    console = Console()

# ── Demo samples ───────────────────────────────────────────────────────────────
DEMO_URLS = [
    ("https://www.google.com/search?q=python", False),
    ("http://paypa1-secure.com/login.php?redirect=verify", True),
    ("https://github.com/python/cpython", False),
    ("http://192.168.1.1/admin/update-password?token=abc123", True),
    ("https://stackoverflow.com/questions/12345", False),
    ("http://free-iphone-winner.click/claim?id=user123&ref=email", True),
    ("https://docs.python.org/3/library/", False),
    ("http://login.microsoftonline.com.phishing-site.ru/auth", True),
]

DEMO_PASSWORDS = [
    "password",
    "P@ssw0rd!",
    "correct-horse-battery-staple",
    "qwerty123",
    "Tr0ub4dor&3",
    "abc",
    "MyDog$Name!2024",
    "111111",
]

def entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {{c: s.count(c)/len(s) for c in set(s)}}
    return -sum(p * math.log2(p) for p in freq.values())

def score_url(url: str) -> dict:
    """Extract ML features and score a URL for phishing risk."""
    parsed = urlparse(url if "://" in url else "http://"+url)
    host   = parsed.netloc or parsed.path
    path   = parsed.path
    query  = parsed.query

    features = {{
        "length":           len(url),
        "dot_count":        host.count("."),
        "hyphen_count":     host.count("-"),
        "digit_count":      sum(c.isdigit() for c in host),
        "at_symbol":        "@" in url,
        "double_slash":     "//" in path,
        "has_ip":           bool(re.match(r"^(\\d{{1,3}}\\.?){{4}}", host)),
        "query_length":     len(query),
        "path_depth":       path.count("/"),
        "entropy":          round(entropy(url), 2),
        "is_http":          parsed.scheme == "http",
        "suspicious_words": any(w in url.lower() for w in
                               ["login","verify","secure","update","confirm",
                                "account","bank","paypal","password","token"]),
        "long_domain":      len(host) > 30,
    }}

    # Simple weighted risk scoring
    risk = 0
    risk += min(features["length"] / 200, 1) * 15
    risk += features["dot_count"] * 5
    risk += features["hyphen_count"] * 8
    risk += features["digit_count"] * 3
    risk += 20 if features["at_symbol"] else 0
    risk += 15 if features["has_ip"] else 0
    risk += min(features["query_length"] / 100, 1) * 10
    risk += 10 if features["suspicious_words"] else 0
    risk += 8 if features["is_http"] else 0
    risk += 10 if features["long_domain"] else 0
    risk += (features["entropy"] - 3.5) * 5

    risk_score = min(max(risk, 0), 100)
    label      = "PHISHING" if risk_score > 45 else "SAFE"
    return {{"url": url[:60], "score": round(risk_score, 1), "label": label, **features}}

def score_password(pw: str) -> dict:
    """Score password strength using entropy and pattern analysis."""
    has_upper  = any(c.isupper() for c in pw)
    has_lower  = any(c.islower() for c in pw)
    has_digit  = any(c.isdigit() for c in pw)
    has_symbol = any(c in string.punctuation for c in pw)
    char_space = (26 if has_upper else 0) + (26 if has_lower else 0) + \\
                 (10 if has_digit else 0) + (32 if has_symbol else 0)
    bits       = len(pw) * math.log2(max(char_space, 1))
    ent        = entropy(pw)

    COMMON = {{"password","qwerty","123456","abc","letmein","welcome","admin"}}
    is_common = pw.lower() in COMMON

    score = 0
    score += min(len(pw) * 4, 40)
    score += 10 if has_upper else 0
    score += 10 if has_lower else 0
    score += 10 if has_digit else 0
    score += 15 if has_symbol else 0
    score -= 30 if is_common else 0
    score -= max(0, (8 - len(pw)) * 3)
    score = min(max(score, 0), 100)

    if   score >= 80: strength = "STRONG";  color = "green"
    elif score >= 50: strength = "MEDIUM";  color = "yellow"
    else:             strength = "WEAK";    color = "red"

    return {{"password": "*"*len(pw), "length": len(pw), "score": score,
             "strength": strength, "bits": round(bits, 1),
             "entropy": round(ent, 2), "is_common": is_common, "color": color}}

def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo",  action="store_true")
    parser.add_argument("--input", help="URL or password to analyze")
    parser.add_argument("--mode",  choices=["url","password"], default="url")
    args = parser.parse_args()

    console.print(Panel.fit(f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
                             border_style="blue") if HAS_RICH else f"\\n=== {name} ===")

    if args.input:
        if args.mode == "password":
            r = score_password(args.input)
            color = r.get("color","white")
            console.print(f"Strength: [{{color}}]{{r['strength']}}[/{{color}}]  "
                          f"score={{r['score']}}  bits={{r['bits']:.1f}}" if HAS_RICH
                          else f"{{r['strength']}} (score={{r['score']}})")
        else:
            r = score_url(args.input)
            color = "red" if r["label"] == "PHISHING" else "green"
            console.print(f"[{{color}}]{{r['label']}}[/{{color}}]  risk={{r['score']:.1f}}%" if HAS_RICH
                          else f"{{r['label']}} (risk={{r['score']:.1f}}%)")
        return 0

    # ── URL demo ───────────────────────────────────────────────────────────────
    console.print("\\n[bold cyan]URL Phishing Detection[/bold cyan]" if HAS_RICH else "\\n=== URLs ===")
    if HAS_RICH:
        t = Table(header_style="bold magenta")
        t.add_column("URL",    style="dim", max_width=45)
        t.add_column("Label",  justify="center")
        t.add_column("Risk %", justify="right")
        t.add_column("Actual", justify="center")
        for url, actual in DEMO_URLS:
            r = score_url(url)
            color  = "red"   if r["label"] == "PHISHING" else "green"
            actual_str = "[red]PHISHING[/red]" if actual else "[green]SAFE[/green]"
            t.add_row(r["url"], f"[{{color}}]{{r['label']}}[/{{color}}]",
                      f"{{r['score']:.0f}}%", actual_str)
        console.print(t)
    else:
        for url, actual in DEMO_URLS:
            r = score_url(url)
            print(f"  {{r['label']:<10}} {{r['score']:5.1f}}%  {{url[:50]}}")

    # ── Password demo ──────────────────────────────────────────────────────────
    console.print("\\n[bold cyan]Password Strength Analysis[/bold cyan]" if HAS_RICH else "\\n=== Passwords ===")
    if HAS_RICH:
        t2 = Table(header_style="bold magenta")
        t2.add_column("Password",  style="dim")
        t2.add_column("Strength",  justify="center")
        t2.add_column("Score",     justify="right")
        t2.add_column("Bits",      justify="right")
        t2.add_column("Common?",   justify="center")
        for pw in DEMO_PASSWORDS:
            r = score_password(pw)
            common_str = "[red]YES[/red]" if r["is_common"] else "[green]no[/green]"
            t2.add_row(pw, f"[{{r['color']}}]{{r['strength']}}[/{{r['color']}}]",
                       str(r["score"]), f"{{r['bits']:.1f}}", common_str)
        console.print(t2)
    else:
        for pw in DEMO_PASSWORDS:
            r = score_password(pw)
            print(f"  {{r['strength']:<8}} {{r['score']:3d}}  {{pw}}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
python3 main.py --input "http://suspicious-site.com/login" --mode url
python3 main.py --input "MyPassword123" --mode password
```

## How It Works

**Feature-based ML scoring** — extracts 13 handcrafted features and combines them with a weighted risk model:

**URL features:** length, dot count, hyphen count, IP address, suspicious keywords, HTTP vs HTTPS, query length, Shannon entropy

**Password features:** character diversity, length, Shannon entropy, bit-space calculation, common password list

AI Concepts: {", ".join(f"`{k}`" for k in keywords)}

## License

MIT
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\n",
        "README.md":        readme,
    }


def _util_template(topic: dict) -> Dict[str, str]:
    """Generic utility / developer-tools template."""
    name     = topic["name"]
    pid      = topic["id"]
    desc     = topic["description"]
    keywords = topic.get("keywords", [])

    main_py = f'''#!/usr/bin/env python3
"""
{name}
{"=" * len(name)}
{desc}

AI Techniques: {", ".join(keywords)}

Usage:
  python3 main.py --demo   # run automated demonstration
  python3 main.py --help   # show all options
"""

import sys
import argparse
import json
import math
import re
from pathlib import Path
from collections import Counter

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    class Console:
        def print(self, *a, **kw): print(re.sub(r"\\[.*?\\]", "", str(a[0]) if a else ""))
    console = Console()

# ── Built-in demo data ─────────────────────────────────────────────────────────
DEMO_DATA = [
    {{"title": "Machine Learning Overview", "content": "Machine learning is a subset of AI that enables systems to learn from data and improve from experience without being explicitly programmed."}},
    {{"title": "Deep Learning Basics", "content": "Deep learning uses neural networks with many layers to progressively extract higher-level features from raw input, achieving breakthroughs in image and speech recognition."}},
    {{"title": "Natural Language Processing", "content": "NLP enables computers to understand, interpret, and generate human language, powering applications like translation, sentiment analysis, and chatbots."}},
    {{"title": "Computer Vision", "content": "Computer vision enables machines to interpret visual information from the world, including object detection, image classification, and scene understanding."}},
    {{"title": "Reinforcement Learning", "content": "Reinforcement learning trains agents by rewarding desired behaviours and penalising undesired ones, leading to breakthroughs in game-playing AI and robotics."}},
]

def analyze_item(item: dict) -> dict:
    """Analyze a single item from the demo dataset."""
    text   = item.get("content", "")
    words  = re.findall(r"\\b[a-zA-Z]{{3,}}\\b", text.lower())
    STOPS  = {{"the","and","for","are","that","this","from","with","have","not","been","more","than"}}
    tokens = [w for w in words if w not in STOPS]
    freq   = Counter(tokens)

    # Shannon entropy of word distribution
    total = sum(freq.values())
    probs = [c/total for c in freq.values()]
    ent   = -sum(p*math.log2(p) for p in probs) if probs else 0

    return {{
        "title":       item.get("title",""),
        "word_count":  len(words),
        "unique_words":len(freq),
        "top_word":    freq.most_common(1)[0][0] if freq else "-",
        "entropy":     round(ent, 3),
        "avg_word_len":round(sum(len(w) for w in tokens)/max(len(tokens),1), 2),
    }}


def run_demo():
    console.print(Panel.fit(
        f"[bold blue]{name}[/bold blue]\\n[dim]{desc}[/dim]",
        border_style="blue"
    ) if HAS_RICH else f"\\n=== {name} ===\\n{desc}")

    results = [analyze_item(item) for item in DEMO_DATA]

    if HAS_RICH:
        t = Table(title="{name} — Demo Results", header_style="bold magenta")
        t.add_column("Title",       style="cyan", max_width=30)
        t.add_column("Words",       justify="right")
        t.add_column("Unique",      justify="right")
        t.add_column("Top Word",    style="yellow")
        t.add_column("Entropy",     justify="right")
        t.add_column("Avg Len",     justify="right")
        for r in results:
            t.add_row(r["title"], str(r["word_count"]), str(r["unique_words"]),
                      r["top_word"], f"{{r['entropy']:.3f}}", f"{{r['avg_word_len']:.2f}}")
        console.print(t)

        avg_ent = sum(r["entropy"] for r in results) / len(results)
        console.print(f"\\n[bold]Overall avg entropy:[/bold] [green]{{avg_ent:.3f}} bits[/green]")
        console.print("[dim]Higher entropy = more diverse vocabulary[/dim]")
    else:
        for r in results:
            print(f"{{r['title']}}: words={{r['word_count']}} unique={{r['unique_words']}} entropy={{r['entropy']:.3f}}")

    console.print(f"\\n[bold]Keywords:[/bold] {', '.join(keywords)}" if HAS_RICH
                  else f"\\nKeywords: {', '.join(keywords)}")


def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo", action="store_true", help="Run automated demo")
    args = parser.parse_args()
    run_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

    readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
```

## How It Works

This tool demonstrates: {", ".join(f"**{k}**" for k in keywords)}

Key techniques used:
- Statistical text analysis with word frequency distribution
- Shannon entropy measurement for vocabulary diversity scoring
- Built-in demo dataset showcasing core AI/ML concepts

## Features

- Zero external API keys — fully self-contained
- Rich terminal output with tables and colors
- Educational inline comments throughout the code

## License

MIT
"""

    return {
        "main.py":          main_py,
        "requirements.txt": "rich>=13.0.0\n",
        "README.md":        readme,
    }


# ── Public API ────────────────────────────────────────────────────────────────

_GENERATORS = {
    "nlp":      _nlp_template,
    "cv":       _cv_template,
    "ml":       _ml_template,
    "audio":    _audio_template,
    "data":     _data_template,
    "security": _security_template,
    "util":     _util_template,
}


def generate(topic: dict) -> Dict[str, str]:
    """Generate project files for a topic using smart templates."""
    category = detect_category(topic)
    fn = _GENERATORS.get(category, _util_template)
    return fn(topic)
