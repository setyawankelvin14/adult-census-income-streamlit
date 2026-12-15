"""CLI script to train Adult Census Income models (Chapters 3-7) and save artifacts."""

from src.modeling import (
    BEST_MODEL_PICKLE_PATH,
    MODEL_BUNDLE_PATH,
    save_bundle,
    train_and_evaluate_all,
)


def main() -> None:
    """Train classification & K-Means clustering models and save joblib/pickle artifacts."""
    print("Training Adult Census Income models (SVM, Decision Tree C4.5, Random Forest, Naive Bayes, HGB + K-Means)...")
    bundle = train_and_evaluate_all()
    saved_path = save_bundle(bundle, MODEL_BUNDLE_PATH)
    size_mb = saved_path.stat().st_size / (1024 * 1024)
    pkl_mb = BEST_MODEL_PICKLE_PATH.stat().st_size / (1024 * 1024)
    print(f"\nBundle saved to: {saved_path} ({size_mb:.2f} MB)")
    print(f"Best model pickle saved to: {BEST_MODEL_PICKLE_PATH} ({pkl_mb:.2f} MB)")
    print(f"Best supervised model: {bundle['best_model_name']}")
    print("\nClassification Leaderboard:")
    print(bundle["leaderboard"].to_string(index=False))
    print(f"\nK-Means Best K={bundle['kmeans']['best_k']} (Silhouette={bundle['kmeans']['best_silhouette']:.4f})")
    print(bundle["kmeans"]["profile_df"].to_string(index=False))


if __name__ == "__main__":
    main()
