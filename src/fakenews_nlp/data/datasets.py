from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split

from ..common.text import clean_text, join_title_and_text, liar_to_binary
from ..common.utils import USER_AGENT, download_file, ensure_dir, extract_zip, stable_hash


LIAR_COLUMNS = [
    "statement_id",
    "label_text",
    "statement",
    "subject",
    "speaker",
    "speaker_job_title",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]


def _save_dataframe(df: pd.DataFrame, path_without_suffix: Path) -> None:
    ensure_dir(path_without_suffix.parent)
    df.to_parquet(path_without_suffix.with_suffix(".parquet"), index=False)
    df.to_csv(path_without_suffix.with_suffix(".csv"), index=False)


def _extract_article_text(url: str, timeout_seconds: int = 25) -> str:
    if not url:
        return ""

    headers = {"User-Agent": USER_AGENT}
    try:
        import trafilatura

        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            extracted = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
            if extracted:
                return extracted
    except Exception:
        pass

    try:
        response = requests.get(url, headers=headers, timeout=timeout_seconds)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = [element.get_text(" ", strip=True) for element in soup.find_all("p")]
        return " ".join(paragraphs)
    except Exception:
        return ""


def _prepare_isot_dataset(config: dict, raw_root: Path, processed_root: Path) -> pd.DataFrame:
    isot_config = config["datasets"]["isot"]
    archive_path = raw_root / "isot" / isot_config["archive_name"]
    extracted_dir = raw_root / "isot" / "extracted"
    download_file(
        isot_config["url"],
        archive_path,
        overwrite=config["downloads"]["overwrite"],
    )
    extract_zip(archive_path, extracted_dir)

    true_df = pd.read_csv(extracted_dir / "True.csv")
    fake_df = pd.read_csv(extracted_dir / "Fake.csv")

    true_df["binary_label"] = 0
    true_df["label_text"] = "real"
    fake_df["binary_label"] = 1
    fake_df["label_text"] = "fake"

    isot_df = pd.concat([true_df, fake_df], ignore_index=True)
    isot_df["dataset"] = "isot"
    isot_df["task_type"] = "article_binary"
    isot_df["source_url"] = ""
    isot_df["text"] = isot_df["text"].fillna("")
    isot_df["title"] = isot_df["title"].fillna("")
    isot_df["subject"] = isot_df["subject"].fillna("")
    isot_df["date"] = isot_df["date"].fillna("")
    isot_df["record_id"] = isot_df.apply(
        lambda row: stable_hash("isot", str(row["title"]), str(row["text"])),
        axis=1,
    )
    isot_df["clean_title"] = isot_df["title"].map(
        lambda value: clean_text(
            value,
            lowercase=config["preprocessing"]["lowercase"],
            remove_urls=config["preprocessing"]["remove_urls"],
        )
    )
    isot_df["clean_text"] = isot_df["text"].map(
        lambda value: clean_text(
            value,
            lowercase=config["preprocessing"]["lowercase"],
            remove_urls=config["preprocessing"]["remove_urls"],
        )
    )
    isot_df["combined_text"] = isot_df.apply(
        lambda row: join_title_and_text(row["clean_title"], row["clean_text"]),
        axis=1,
    )

    output_columns = [
        "record_id",
        "dataset",
        "task_type",
        "label_text",
        "binary_label",
        "title",
        "text",
        "subject",
        "date",
        "source_url",
        "clean_title",
        "clean_text",
        "combined_text",
    ]
    isot_df = isot_df[output_columns]
    _save_dataframe(isot_df, processed_root / "isot" / "all")
    return isot_df


def _prepare_liar_dataset(config: dict, raw_root: Path, processed_root: Path) -> pd.DataFrame:
    liar_config = config["datasets"]["liar"]
    liar_root = raw_root / "liar"
    half_true_policy = config["preprocessing"]["liar_half_true_policy"]
    frames: list[pd.DataFrame] = []

    for split_name, split_url in liar_config["files"].items():
        split_path = liar_root / f"{split_name}.tsv"
        download_file(
            split_url,
            split_path,
            overwrite=config["downloads"]["overwrite"],
        )
        frame = pd.read_csv(split_path, sep="\t", header=None, names=LIAR_COLUMNS)
        frame["dataset"] = "liar"
        frame["task_type"] = "claim_veracity"
        frame["split"] = split_name
        frame["title"] = ""
        frame["text"] = frame["statement"].fillna("")
        frame["source_url"] = ""
        frame["binary_label"] = frame["label_text"].map(
            lambda label: liar_to_binary(label, half_true_policy=half_true_policy)
        )
        frame["record_id"] = frame.apply(
            lambda row: stable_hash("liar", str(row["statement_id"]), str(row["statement"])),
            axis=1,
        )
        frame["clean_title"] = ""
        frame["clean_text"] = frame["text"].map(
            lambda value: clean_text(
                value,
                lowercase=config["preprocessing"]["lowercase"],
                remove_urls=config["preprocessing"]["remove_urls"],
            )
        )
        frame["combined_text"] = frame["clean_text"]
        frames.append(frame)

        output_columns = [
            "record_id",
            "dataset",
            "task_type",
            "split",
            "label_text",
            "binary_label",
            "statement_id",
            "speaker",
            "speaker_job_title",
            "subject",
            "state_info",
            "party_affiliation",
            "context",
            "title",
            "text",
            "source_url",
            "clean_title",
            "clean_text",
            "combined_text",
        ]
        split_df = frame[output_columns]
        _save_dataframe(split_df, processed_root / "liar" / split_name)

        binary_split_df = split_df[split_df["binary_label"].notna()].copy()
        _save_dataframe(binary_split_df, processed_root / "liar" / f"{split_name}_binary")

    return pd.concat(frames, ignore_index=True)


def _prepare_fakenewsnet_dataset(config: dict, raw_root: Path, processed_root: Path) -> pd.DataFrame:
    fakenewsnet_config = config["datasets"]["fakenewsnet"]
    fakenewsnet_root = raw_root / "fakenewsnet"
    frames: list[pd.DataFrame] = []
    max_article_fetch = int(fakenewsnet_config.get("max_article_fetch", 0) or 0)
    crawl_article_text = bool(fakenewsnet_config.get("crawl_article_text", False))
    fetched_count = 0

    for file_key, file_url in fakenewsnet_config["files"].items():
        csv_path = fakenewsnet_root / f"{file_key}.csv"
        download_file(
            file_url,
            csv_path,
            overwrite=config["downloads"]["overwrite"],
        )
        frame = pd.read_csv(csv_path)
        is_fake = file_key.endswith("fake")
        frame["binary_label"] = 1 if is_fake else 0
        frame["label_text"] = "fake" if is_fake else "real"
        frame["dataset"] = "fakenewsnet"
        frame["task_type"] = "article_binary"
        frame["source_name"] = file_key.replace("_fake", "").replace("_real", "")
        frame["title"] = frame["title"].fillna("")
        frame["text"] = ""
        url_column = "url" if "url" in frame.columns else "news_url" if "news_url" in frame.columns else None
        frame["source_url"] = frame[url_column].fillna("") if url_column else ""
        if "id" not in frame.columns:
            frame["id"] = ""
        if "tweet_ids" not in frame.columns:
            frame["tweet_ids"] = ""

        if crawl_article_text and fetched_count < max_article_fetch:
            texts: list[str] = []
            for url in frame["source_url"]:
                if fetched_count >= max_article_fetch:
                    texts.append("")
                    continue
                article_text = _extract_article_text(
                    url,
                    timeout_seconds=config["rag"].get("timeout_seconds", 25),
                )
                texts.append(article_text)
                if article_text:
                    fetched_count += 1
            frame["text"] = texts

        frame["record_id"] = frame.apply(
            lambda row: stable_hash("fakenewsnet", str(row.get("id", "")), str(row["title"])),
            axis=1,
        )
        frame["clean_title"] = frame["title"].map(
            lambda value: clean_text(
                value,
                lowercase=config["preprocessing"]["lowercase"],
                remove_urls=config["preprocessing"]["remove_urls"],
            )
        )
        frame["clean_text"] = frame["text"].map(
            lambda value: clean_text(
                value,
                lowercase=config["preprocessing"]["lowercase"],
                remove_urls=config["preprocessing"]["remove_urls"],
            )
        )
        frame["combined_text"] = frame.apply(
            lambda row: join_title_and_text(row["clean_title"], row["clean_text"]),
            axis=1,
        )
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    output_columns = [
        "record_id",
        "dataset",
        "task_type",
        "label_text",
        "binary_label",
        "source_name",
        "id",
        "tweet_ids",
        "title",
        "text",
        "source_url",
        "clean_title",
        "clean_text",
        "combined_text",
    ]
    combined = combined[output_columns]
    _save_dataframe(combined, processed_root / "fakenewsnet" / "all")
    return combined


def _drop_duplicate_rows(df: pd.DataFrame, enabled: bool) -> pd.DataFrame:
    if not enabled:
        return df
    dedupe_key = df["combined_text"].fillna("")
    filtered = df.assign(_dedupe_key=dedupe_key)
    filtered = filtered[filtered["_dedupe_key"].str.len() > 0]
    filtered = filtered.drop_duplicates(subset=["dataset", "_dedupe_key"]).drop(columns=["_dedupe_key"])
    return filtered


def _split_frame(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if round(train_ratio + val_ratio + test_ratio, 5) != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    if len(df) < 10:
        raise ValueError("Need at least 10 rows to create train/val/test split")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["binary_label"],
        random_state=random_seed,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["binary_label"],
        random_state=random_seed,
    )
    return train_df, val_df, test_df


def _save_split_bundle(dataset_root: Path, splits: list[tuple[str, pd.DataFrame]]) -> None:
    for split_name, split_df in splits:
        split_df = split_df.reset_index(drop=True)
        _save_dataframe(split_df, dataset_root / split_name)


def prepare_datasets(config: dict) -> dict[str, Path]:
    raw_root = ensure_dir(config["paths"]["raw_data_dir"])
    processed_root = ensure_dir(config["paths"]["processed_data_dir"])

    prepared_frames: list[pd.DataFrame] = []
    if config["datasets"]["isot"]["enabled"]:
        prepared_frames.append(_prepare_isot_dataset(config, raw_root, processed_root))
    if config["datasets"]["liar"]["enabled"]:
        prepared_frames.append(_prepare_liar_dataset(config, raw_root, processed_root))
    if config["datasets"]["fakenewsnet"]["enabled"]:
        prepared_frames.append(_prepare_fakenewsnet_dataset(config, raw_root, processed_root))

    all_rows = pd.concat(prepared_frames, ignore_index=True, sort=False)
    binary_df = all_rows[all_rows["task_type"] == "article_binary"].copy()
    binary_df = binary_df[
        binary_df["combined_text"].fillna("").str.len() >= config["preprocessing"]["min_text_chars"]
    ]
    binary_df = _drop_duplicate_rows(binary_df, enabled=config["preprocessing"]["dedupe_on_combined_text"])

    train_frames: list[pd.DataFrame] = []
    val_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []
    for dataset_name, dataset_frame in binary_df.groupby("dataset"):
        train_df, val_df, test_df = _split_frame(
            dataset_frame,
            train_ratio=config["preprocessing"]["train_ratio"],
            val_ratio=config["preprocessing"]["val_ratio"],
            test_ratio=config["preprocessing"]["test_ratio"],
            random_seed=config["preprocessing"]["random_seed"],
        )
        dataset_root = processed_root / dataset_name
        _save_split_bundle(
            dataset_root,
            [("train", train_df), ("val", val_df), ("test", test_df)],
        )
        train_frames.append(train_df)
        val_frames.append(val_df)
        test_frames.append(test_df)

    combined_root = processed_root / "combined_binary"
    _save_split_bundle(
        combined_root,
        [
            ("train", pd.concat(train_frames, ignore_index=True)),
            ("val", pd.concat(val_frames, ignore_index=True)),
            ("test", pd.concat(test_frames, ignore_index=True)),
        ],
    )

    combined_all_root = processed_root / "all_datasets"
    _save_dataframe(all_rows.reset_index(drop=True), combined_all_root / "all")
    _save_dataframe(binary_df.reset_index(drop=True), combined_all_root / "binary_all")

    return {
        "all_datasets": combined_all_root / "all.parquet",
        "binary_train": combined_root / "train.parquet",
        "binary_val": combined_root / "val.parquet",
        "binary_test": combined_root / "test.parquet",
    }
