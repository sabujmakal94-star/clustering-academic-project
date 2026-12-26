"""Deterministic dataset generator for Clustering Academic Project (Customer & Learner Segmentation)."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_segmentation_dataset(n_samples: int = 1200, seed: int = 112) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    counts = [295, 295, 290, 290, 30]
    frames = []

    # Cluster 0: Affluent Active Champions (High income, high spend, high engagement, low discount)
    frames.append(pd.DataFrame({
        "monthly_income_k": rng.normal(96, 7, counts[0]),
        "annual_spending_score": rng.normal(86, 6, counts[0]),
        "session_frequency_wk": rng.normal(6.5, 0.7, counts[0]),
        "avg_session_minutes": rng.normal(48, 5, counts[0]),
        "modules_completed": rng.normal(14, 1.2, counts[0]),
        "discount_sensitivity": rng.normal(18, 5, counts[0]),
    }))
    # Cluster 1: Mid-Tier Balanced Regulars (Mid income, mid spend, mid engagement, mid discount)
    frames.append(pd.DataFrame({
        "monthly_income_k": rng.normal(56, 6, counts[1]),
        "annual_spending_score": rng.normal(52, 6, counts[1]),
        "session_frequency_wk": rng.normal(3.6, 0.6, counts[1]),
        "avg_session_minutes": rng.normal(29, 4, counts[1]),
        "modules_completed": rng.normal(8, 1.2, counts[1]),
        "discount_sensitivity": rng.normal(55, 6, counts[1]),
    }))
    # Cluster 2: Affluent Dormant Members (High income, low spend, low engagement, low discount)
    frames.append(pd.DataFrame({
        "monthly_income_k": rng.normal(92, 7, counts[2]),
        "annual_spending_score": rng.normal(20, 5, counts[2]),
        "session_frequency_wk": rng.normal(1.2, 0.4, counts[2]),
        "avg_session_minutes": rng.normal(14, 3.5, counts[2]),
        "modules_completed": rng.normal(2, 1.0, counts[2]),
        "discount_sensitivity": rng.normal(28, 6, counts[2]),
    }))
    # Cluster 3: Budget Deal-Seeker Power Users (Low income, high spend/engagement, very high discount sensitivity)
    frames.append(pd.DataFrame({
        "monthly_income_k": rng.normal(28, 5, counts[3]),
        "annual_spending_score": rng.normal(78, 6, counts[3]),
        "session_frequency_wk": rng.normal(7.2, 0.7, counts[3]),
        "avg_session_minutes": rng.normal(52, 5, counts[3]),
        "modules_completed": rng.normal(13, 1.3, counts[3]),
        "discount_sensitivity": rng.normal(88, 5, counts[3]),
    }))
    # Outliers / noise (~2.5%)
    frames.append(pd.DataFrame({
        "monthly_income_k": rng.uniform(15, 130, counts[4]),
        "annual_spending_score": rng.uniform(2, 99, counts[4]),
        "session_frequency_wk": rng.uniform(0.3, 9.5, counts[4]),
        "avg_session_minutes": rng.uniform(5, 70, counts[4]),
        "modules_completed": rng.uniform(0, 16, counts[4]),
        "discount_sensitivity": rng.uniform(5, 98, counts[4]),
    }))

    df = pd.concat(frames, ignore_index=True)
    df["monthly_income_k"] = df["monthly_income_k"].clip(15, 135).round(2)
    df["annual_spending_score"] = df["annual_spending_score"].clip(1, 100).round(2)
    df["session_frequency_wk"] = df["session_frequency_wk"].clip(0.2, 10.0).round(2)
    df["avg_session_minutes"] = df["avg_session_minutes"].clip(4, 75).round(1)
    df["modules_completed"] = df["modules_completed"].clip(0, 16).round().astype(int)
    df["discount_sensitivity"] = df["discount_sensitivity"].clip(1, 100).round(2)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "profile_id", [f"PROF-{1000 + i}" for i in range(len(df))])
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "student_customer_segmentation.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_segmentation_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
