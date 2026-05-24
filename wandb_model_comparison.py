import wandb
import pandas as pd


def fetch_wandb_metrics(project_name: str = "pascal-voc-efficient-seg") -> pd.DataFrame:
    """
    Fetch metrics from all runs in wandb project and create comparison table.

    Args:
        project_name: Name of wandb project

    Returns:
        DataFrame with model comparison metrics
    """
    api = wandb.Api()
    runs = api.runs(project_name)
    results = []

    print(f"Found {len(runs)} runs in project '{project_name}'")
    print("Fetching metrics...")

    for run in runs:
        try:
            run_name = run.name
            if "_f1" not in run_name:
                continue

            model_name = run_name.replace("_f1", "")
            summary = run.summary
            config = run.config

            gflops = summary.get("deployable_gflops")
            dice_score = summary.get("best_val_dice")
            params = config.get("params")
            dice_per_gflops = summary.get("dice_per_gflops")
            learning_rate = config.get("learning_rate")
            batch_size = config.get("batch_size")
            weight_decay = config.get("weight_decay")

            results.append(
                {
                    "Model": model_name,
                    "GFLOPs": gflops,
                    "Dice Score": dice_score,
                    "Parameters": params,
                    "Dice/GFLOPs": dice_per_gflops,
                    "Epochs": len(run.history()),
                    "Learning Rate": learning_rate,
                    "Batch Size": batch_size,
                    "Weight Decay": weight_decay,
                    "Run ID": run.id,
                    "Run Name": run.name,
                }
            )

        except Exception as e:
            print(f"Error processing run {run.name}: {e}")
            continue

    df = pd.DataFrame(results)

    if len(df) == 0:
        print("No valid runs found!")
        return df

    df = df.sort_values("Dice/GFLOPs", ascending=False)
    df = df.reset_index(drop=True)
    nan_mask = df["Dice/GFLOPs"].isna()
    df = pd.concat([df[~nan_mask], df[nan_mask]]).reset_index(drop=True)

    return df


def print_comparison_table(df: pd.DataFrame):
    """Print formatted comparison table"""
    if len(df) == 0:
        print("No data to display!")
        return

    print("\n" + "=" * 120)
    print("MODEL COMPARISON TABLE")
    print("=" * 120)

    print(
        f"{'Model':<25} {'GFLOPs':<10} {'Dice Score':<12} {'Parameters':<12} {'Dice/GFLOPs':<12} {'Epochs':<8}"
    )
    print("-" * 120)

    for _, row in df.iterrows():
        model = row["Model"]
        gflops = f"{row['GFLOPs']:.6f}" if pd.notna(row["GFLOPs"]) else "N/A"
        dice = f"{row['Dice Score']:.4f}" if pd.notna(row["Dice Score"]) else "N/A"
        params = f"{int(row['Parameters']):,}" if pd.notna(row["Parameters"]) else "N/A"
        ratio = f"{row['Dice/GFLOPs']:.2f}" if pd.notna(row["Dice/GFLOPs"]) else "N/A"
        epochs = f"{int(row['Epochs'])}" if pd.notna(row["Epochs"]) else "N/A"

        print(
            f"{model:<25} {gflops:<10} {dice:<12} {params:<12} {ratio:<12} {epochs:<8}"
        )

    print("=" * 120)

    print("\nADDITIONAL RUN INFORMATION:")
    print("-" * 80)
    print(f"{'Model':<25} {'LR':<10} {'Batch':<8} {'Weight Decay':<12} {'Run ID':<12}")
    print("-" * 80)

    for _, row in df.iterrows():
        model = row["Model"]
        lr = f"{row['Learning Rate']:.0e}" if pd.notna(row["Learning Rate"]) else "N/A"
        batch = f"{int(row['Batch Size'])}" if pd.notna(row["Batch Size"]) else "N/A"
        wd = f"{row['Weight Decay']:.0e}" if pd.notna(row["Weight Decay"]) else "N/A"
        run_id = row["Run ID"][:8] if pd.notna(row["Run ID"]) else "N/A"

        print(f"{model:<25} {lr:<10} {batch:<8} {wd:<12} {run_id:<12}")

    print("=" * 120)


def print_summary_stats(df: pd.DataFrame):
    """Print summary statistics"""
    if len(df) == 0:
        return

    print("\nSUMMARY STATISTICS:")
    print("-" * 40)

    best_dice = (
        df.loc[df["Dice Score"].idxmax()] if pd.notna(df["Dice Score"]).any() else None
    )
    best_efficiency = (
        df.loc[df["Dice/GFLOPs"].idxmax()]
        if pd.notna(df["Dice/GFLOPs"]).any()
        else None
    )
    lightest = df.loc[df["GFLOPs"].idxmin()] if pd.notna(df["GFLOPs"]).any() else None
    smallest = (
        df.loc[df["Parameters"].idxmin()] if pd.notna(df["Parameters"]).any() else None
    )

    if best_dice is not None:
        print(f"Best Dice Score: {best_dice['Model']} ({best_dice['Dice Score']:.4f})")

    if best_efficiency is not None:
        print(
            f"Best Efficiency (Dice/GFLOPs): {best_efficiency['Model']} ({best_efficiency['Dice/GFLOPs']:.2f})"
        )

    if lightest is not None:
        print(f"Lightest Model: {lightest['Model']} ({lightest['GFLOPs']:.6f} GFLOPs)")

    if smallest is not None:
        print(
            f"Smallest Model: {smallest['Model']} ({int(smallest['Parameters']):,} params)"
        )

    valid_gflops = df[df["GFLOPs"].notna()]
    valid_dice = df[df["Dice Score"].notna()]

    if len(valid_gflops) > 0:
        print(f"\nAverage GFLOPs: {valid_gflops['GFLOPs'].mean():.6f}")
        print(f"Average Dice Score: {valid_dice['Dice Score'].mean():.4f}")
        print(f"Average Parameters: {df['Parameters'].mean():.0f}")

    print("=" * 40)


def main():
    """Main function"""
    try:
        df = fetch_wandb_metrics()

        if len(df) == 0:
            print("No valid runs found. Please check")
            return

        print_comparison_table(df)
        print_summary_stats(df)

        print("\nTOP 5 MOST EFFICIENT MODELS (Dice/GFLOPs):")
        print("-" * 60)

        valid_df = df[df["Dice/GFLOPs"].notna() & (df["Dice/GFLOPs"] != "N/A")]
        if len(valid_df) > 0:
            valid_df = valid_df.copy()
            valid_df["Dice/GFLOPs"] = pd.to_numeric(valid_df["Dice/GFLOPs"])
            top_efficient = valid_df.nlargest(5, "Dice/GFLOPs")
            for i, (_, row) in enumerate(top_efficient.iterrows(), 1):
                print(
                    f"{i}. {row['Model']}: {row['Dice/GFLOPs']:.2f} "
                    f"(Dice: {row['Dice Score']:.4f}, GFLOPs: {row['GFLOPs']:.6f})"
                )
        else:
            print("No valid efficiency data found.")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
