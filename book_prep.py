import pandas as pd
import datetime as dt
import requests
import numpy as np
import requests_cache


requests_cache.install_cache('req_cache')


def split_dates_read(series: pd.Series) -> pd.DataFrame:
    """
    Split a 'Dates Read' string column into 'Date Started' and 'Date Read'.

    Handles:
    1) Optional surrounding brackets: "[...]" -> "..."
    2) Comma-separated list of entries: pick the entry whose Date Read is latest
       (most recent). Each entry can be either:
         - single date: "YYYY/MM/DD" (=> Date Read, Date Started = NaT)
         - range: "YYYY/MM/DD-YYYY/MM/DD" (=> start, read)

    Returns datetime64[ns] columns with NaT for missing/invalid.
    """

    # Use positional row IDs so duplicate input indexes cannot merge books.
    s = pd.Series(series.array, index=pd.RangeIndex(len(series)), dtype="string")

    # Remove optional surrounding brackets, and trim whitespace
    s = s.str.strip().str.removeprefix("[").str.removesuffix("]").str.strip()

    # Handle comma seperated list - Ssplit into comma-separated tokens and explode
    tokens = (
        s.str.split(",", expand=False)
         .explode()
         .astype("string")
         .str.strip()
    )
    # Keep each source row ID, then give every exploded token a unique index.
    row_id = tokens.index.to_numpy()
    tokens = tokens.reset_index(drop=True)
    # Split each token into start/end by dash (only once)
    parts = tokens.str.split("-", n=1, expand=True)
    left = parts[0].astype("string").str.strip()
    right = parts[1].astype("string").str.strip() if parts.shape[1] > 1 else pd.Series(pd.NA, index=tokens.index, dtype="string")
    # Parse dates
    start = pd.to_datetime(left, format="%Y/%m/%d", errors="coerce")
    read  = pd.to_datetime(right, format="%Y/%m/%d", errors="coerce")
    # If no dash, treat left as Date Read and Date Started = NaT
    single_mask = right.isna()
    read = read.where(~single_mask, start)
    start = start.where(~single_mask)

    # Build exploded candidates
    candidates = pd.DataFrame({
        "row_id": row_id,
        "Date Started": start,
        "Date Read": read,
    })

    # Ignore tokens without a parseable read date before selecting each row's latest.
    valid_candidates = candidates[candidates["Date Read"].notna()]
    best_pos = valid_candidates.groupby("row_id")["Date Read"].idxmax()

    out = valid_candidates.loc[best_pos.values].set_index("row_id")

    # Reindex to match the input series' index (preserve rows that were all-NaN)
    out = out[["Date Started", "Date Read"]].reindex(pd.RangeIndex(len(series)))
    out.index = series.index
    return out

def get_page_count_openlibrary(isbn):
    if pd.isna(isbn) or not isbn:
        return None
    try:
        response = requests.get(f"https://openlibrary.org/isbn/{isbn}.json", timeout=10)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        edition = response.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"Open Library lookup failed for {isbn}: {exc}")
        return None

    # Some editions only have a pagination string. Ignore ambiguous ranges.
    for field in ("number_of_pages", "pagination"):
        value = str(edition.get(field, "")).strip()
        if value.isdecimal() and int(value) > 0:
            return int(value)
    return None


def prep(book_df, start_date_filter=None):
    book_df['Last Date Read'] = pd.to_datetime(book_df['Last Date Read'])
    book_df[["Date Started", "Date Read"]] = split_dates_read(book_df["Dates Read"])
    book_df = (book_df
                    .drop(columns=["Owned?", 
                                "Content Warning Description", "Content Warnings", 
                                "Read Count", "Dates Read", "Last Date Read", 
                                "Date Added", "Format", "Contributors",
                                "Character- or Plot-Driven?", 
                                "Strong Character Development?",
                                "Loveable Characters?",
                                "Diverse Characters?",
                                "Flawed Characters?"])
                    .rename(columns={"Authors": "Author", "ISBN/UID": "ISBN13"})
                    .dropna(axis=1, how="all"))
    date_columns = ['Date Read', 'Date Started']
    for c in date_columns:
        book_df[c] = pd.to_datetime(book_df[c])
    book_df["Year Read"] = book_df["Date Read"].dt.year
    book_df["ISBN13"] = book_df["ISBN13"].str.replace(r"\D+", "", regex=True)
    book_df = book_df.sort_values("Date Started")
    
    book_df = book_df.query("`Read Status` == 'read'")
    if start_date_filter is not None:
        book_df = book_df.query("`Date Read` >= @start_date_filter")
    book_df['Finished'] = book_df['Date Read'].notnull()
    # if book has not been finished, set Date Read to Dec 31. This is done for plotting purposes. 

    year = start_date_filter.year if start_date_filter is not None else dt.datetime.now().year
    book_df['Date Read'] = book_df['Date Read'].fillna(dt.datetime(year,12,31))

    book_df.loc[book_df['Title'].str.startswith("The Story of Edgar Sawtelle"), "ISBN13"] = "9780061374234"
    book_df.loc[book_df['Title'].str.startswith("Exit Party"), "ISBN13"] = "9780593321461"
    book_df.loc[book_df['Title'].str.startswith("Stoner"), "ISBN13"] = "9781590171998"
    book_df.loc[book_df['Title'].str.startswith("Factotum"), "ISBN13"] = "9780753518144"
    book_df.loc[book_df['Title'].str.startswith("Country People"), "ISBN13"] = "9798217197453"
    book_df.loc[book_df['Title'].str.startswith("If Anyone Builds It, Everyone Dies"), "ISBN13"] = "9780316601115"

    metadata = pd.read_csv("additional_metadata.csv")
    for frame in (book_df, metadata):
        frame["Title"] = frame["Title"].str.strip()
    book_df = book_df.merge(metadata, on=["Title", "Author"], how="left", validate="many_to_one")

    # Use sourced edition counts for gaps in Open Library.
    known_pages = pd.read_csv("page_counts.csv", dtype={"ISBN13": str}).set_index("ISBN13")["pages"]
    if "pageCount" not in book_df:
        book_df["pageCount"] = np.nan

    mask = book_df["pageCount"].fillna(0).le(0)
    book_df.loc[mask, "pageCount"] = book_df.loc[mask, "ISBN13"].map(known_pages)
    mask = book_df["pageCount"].isna()
    book_df.loc[mask, "pageCount"] = book_df.loc[mask, "ISBN13"].apply(get_page_count_openlibrary)

    return book_df

