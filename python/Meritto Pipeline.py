"""
Meritto (NoPaperForms) CRM Lead Extraction & Cleaning Pipeline
---------------------------------------------------------------
Fetches all leads from the Meritto CRM API (with pagination, retry,
rate-limit handling, and schema validation), cleans and standardizes
them into a Pandas DataFrame, validates data quality, and exports to CSV.

Setup:
    export MERITTO_ACCESS_KEY="your_access_key"
    export MERITTO_SECRET_KEY="your_secret_key"

Note on scope:
    This script covers EXTRACTION only. Downstream failures (SQL Server
    connection drops, Tableau refresh issues) are not -- and cannot be --
    handled here; they belong in the load/transform stage that consumes
    this script's CSV output.
"""

import os
import re
import sys
import time
import logging
import pandas as pd
import requests

# -------------------------------------------------------------------
# 1. LOGGING CONFIGURATION
# -------------------------------------------------------------------
def setup_logging(log_file: str = "meritto_pipeline.log") -> logging.Logger:
    """Configure and return the pipeline logger.

    Console gets INFO and above (keeps the terminal readable while the
    script runs); the file gets DEBUG and above (a fuller record to dig
    through later if something goes wrong).
    """
    logger = logging.getLogger("MerittoPipeline")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:  # avoid duplicate handlers if this is called more than once
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = setup_logging()

# -------------------------------------------------------------------
# 2. CONFIGURATION & CREDENTIALS
# -------------------------------------------------------------------
BASE_URL = "https://api.nopaperforms.io/v1/lead/get-leads"  # Meritto REST endpoint

try:
    ACCESS_KEY = os.environ["MERITTO_ACCESS_KEY"]
    SECRET_KEY = os.environ["MERITTO_SECRET_KEY"]
except KeyError as missing:
    raise SystemExit(
        f"Missing required environment variable: {missing}. "
        "Set MERITTO_ACCESS_KEY and MERITTO_SECRET_KEY before running."
    )

HEADERS = {
    "access-key": ACCESS_KEY,
    "secret-key": SECRET_KEY,
    "Content-Type": "application/json",
}

# Expected top-level shape of a successful response. Used to detect
# silent API schema drift (Problem #1) before we try to parse anything.
EXPECTED_RESPONSE_KEYS = {"status", "data"}
EXPECTED_DATA_KEYS = {"leads"}  # next_page_token is optional (absent on last page)


class CredentialError(Exception):
    """Raised when the API rejects credentials (expired/revoked mid-run)."""
    pass


class SchemaError(Exception):
    """Raised when the API response doesn't match the expected shape."""
    pass


# -------------------------------------------------------------------
# 3. PAGINATED DATA EXTRACTION (retry, backoff, rate-limit, schema check)
# -------------------------------------------------------------------
def fetch_all_meritto_leads(page_size: int = 100, max_retries: int = 3) -> list:
    """Fetch all leads from Meritto CRM.

    Handles:
      - transient network errors (retry with exponential backoff)
      - 429 rate limiting (honors Retry-After header, or a longer fixed wait)
      - 401/403 credential failures (fails fast and loudly, no pointless retry)
      - unexpected response shape (fails fast rather than silently returning junk)

    Returns whatever has been successfully fetched so far if a later page
    ultimately fails -- partial data is preserved rather than discarded.
    """
    all_leads = []
    page_token = None
    page_count = 1

    logger.info("Starting data ingestion from Meritto CRM...")

    while True:
        payload = {"page_size": page_size}
        if page_token:
            payload["page_token"] = page_token

        data = None
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(
                    BASE_URL, headers=HEADERS, json=payload, timeout=15
                )

                # --- Problem #3: credential expiry mid-run ---
                # Fail fast and clearly instead of burning retries on a
                # request that will never succeed.
                if response.status_code in (401, 403):
                    logger.error(
                        f"Credential error (HTTP {response.status_code}) on page "
                        f"{page_count}. Access/secret key may be expired or revoked."
                    )
                    raise CredentialError(
                        f"Meritto API rejected credentials (HTTP {response.status_code})."
                    )

                # --- Problem #2: rate limiting beyond simple retries ---
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    wait = int(retry_after) if retry_after and retry_after.isdigit() else 60
                    logger.warning(
                        f"Rate limited (429) on page {page_count}. "
                        f"Waiting {wait}s before retrying..."
                    )
                    time.sleep(wait)
                    continue  # retry this attempt without counting it as a normal failure

                response.raise_for_status()
                data = response.json()
                break  # success -- exit retry loop

            except CredentialError:
                # Not retryable -- stop the whole run and surface it to the caller.
                raise
            except requests.exceptions.RequestException as e:
                wait = 2 ** attempt  # exponential backoff: 2s, 4s, 8s...
                logger.warning(
                    f"Page {page_count}, attempt {attempt}/{max_retries} failed: {e}"
                )
                if attempt < max_retries:
                    logger.info(f"Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(
                        f"Max retries reached on page {page_count}. "
                        f"Stopping and returning {len(all_leads)} leads fetched so far."
                    )
                    return all_leads

        if data is None:
            # Only reachable if every attempt hit the 429 branch and looped
            # without ever breaking out successfully -- treat as a hard stop
            # to avoid spinning forever.
            logger.error(f"Unable to get a usable response on page {page_count}.")
            return all_leads

        # --- Problem #1: schema drift detection ---
        missing_top = EXPECTED_RESPONSE_KEYS - data.keys()
        if missing_top:
            raise SchemaError(
                f"Unexpected API response shape: missing top-level key(s) {missing_top}. "
                "Meritto may have changed its API -- verify before proceeding."
            )

        if not data.get("status", False):
            logger.error(f"API Error: {data.get('message', 'Unknown error response')}")
            break

        response_data = data.get("data", {})
        missing_data_keys = EXPECTED_DATA_KEYS - response_data.keys()
        if missing_data_keys:
            raise SchemaError(
                f"Unexpected API response shape: missing key(s) {missing_data_keys} "
                "under 'data'. Meritto may have changed its API -- verify before proceeding."
            )

        leads_batch = response_data.get("leads", [])
        if not leads_batch:
            logger.info("No more leads returned by API.")
            break

        all_leads.extend(leads_batch)
        logger.info(
            f"Page {page_count}: fetched {len(leads_batch)} leads "
            f"(total so far: {len(all_leads)})"
        )

        page_token = response_data.get("next_page_token")
        if not page_token:
            logger.info("Reached last page.")
            break

        page_count += 1
        time.sleep(0.2)  # slight delay to respect API rate limits

    return all_leads


# -------------------------------------------------------------------
# 4. PANDAS TRANSFORMATION, CLEANING & DATA QUALITY VALIDATION
# -------------------------------------------------------------------
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def process_leads_to_dataframe(raw_leads: list) -> pd.DataFrame:
    """Convert raw JSON leads into a clean, structured Pandas DataFrame,
    and flag (not silently drop) data quality issues."""
    if not raw_leads:
        logger.warning("No lead data to process.")
        return pd.DataFrame()

    df = pd.json_normalize(raw_leads)
    df.columns = [col.lower().replace(".", "_") for col in df.columns]
    logger.info(f"Columns received from API: {df.columns.tolist()}")

    # Convert likely date/timestamp columns, but verify conversion succeeded.
    candidate_date_cols = [
        col for col in df.columns if "date" in col or "created" in col
    ]
    for col in candidate_date_cols:
        converted = pd.to_datetime(df[col], errors="coerce")
        if converted.notna().any():
            df[col] = converted
        else:
            logger.warning(
                f"Column '{col}' matched date-like naming but produced no valid "
                "dates -- left as-is. Verify this is actually a date field."
            )

    if "name" in df.columns:
        df["name"] = df["name"].astype(str).str.strip().str.title()
    if "email" in df.columns:
        df["email"] = df["email"].astype(str).str.strip().str.lower()
    if "source" in df.columns:
        df["source"] = df["source"].fillna("Organic / Direct Walk-in")

    # --- Problem #4: data quality validation ---
    # These are flagged via logging, not silently dropped -- decide
    # deliberately whether to filter them out downstream.
    total_rows = len(df)

    if "email" in df.columns:
        invalid_email_mask = ~df["email"].str.match(EMAIL_PATTERN, na=True)
        invalid_count = invalid_email_mask.sum()
        if invalid_count:
            logger.warning(
                f"{invalid_count}/{total_rows} rows have missing or malformed emails."
            )

    duplicate_subset = [c for c in ("email", "name") if c in df.columns]
    if duplicate_subset:
        dup_count = df.duplicated(subset=duplicate_subset, keep=False).sum()
        if dup_count:
            logger.warning(
                f"{dup_count}/{total_rows} rows appear to be duplicate leads "
                f"(matched on {duplicate_subset})."
            )

    blank_rows = df.isna().all(axis=1).sum()
    if blank_rows:
        logger.warning(f"{blank_rows}/{total_rows} rows are entirely blank.")

    return df


# -------------------------------------------------------------------
# 5. EXECUTION FLOW
# -------------------------------------------------------------------
if __name__ == "__main__":
    try:
        raw_data = fetch_all_meritto_leads(page_size=100)
    except CredentialError as e:
        logger.error(f"Stopping: {e}")
        raise SystemExit(1)
    except SchemaError as e:
        logger.error(f"Stopping: {e}")
        raise SystemExit(1)

    leads_df = process_leads_to_dataframe(raw_data)

    logger.info(f"Total leads processed: {len(leads_df)}")
    if not leads_df.empty:
        logger.info(f"DataFrame shape: {leads_df.shape}")

    # --- Problem #5: disk / permission errors on save ---
    if not leads_df.empty:
        output_path = "meritto_clean_leads.csv"
        try:
            leads_df.to_csv(output_path, index=False)
            logger.info(f"Saved clean dataset to '{output_path}'")
        except OSError as e:
            logger.error(
                f"Failed to write '{output_path}': {e}. "
                "Check disk space, folder permissions, and that the file "
                "isn't open in another program."
            )
    else:
        logger.warning("No data to save -- skipping CSV export.")

    # --- Problem #6: downstream stages (SQL Server, Tableau) ---
    # Out of scope for this script by design. Handle connection/schema
    # errors explicitly in whatever script performs the SQLAlchemy load step.