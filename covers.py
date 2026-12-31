import re
import warnings
from io import BytesIO
from pathlib import Path
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
import pandas as pd
import math

fill_color = "#EAEAEA"  # matches lstarnes.com background
override_images = {
    "Midnight in the Garden of Good and Evil": "https://upload.wikimedia.org/wikipedia/en/4/46/Midnight_in_the_Garden_of_Good_and_Evil_cover.jpg"
}
output_size = (180, 270)
modified_covers_output_folder = "modified_covers"

# Use ISBN-10 so the same exclusion applies to both ISBN formats.
AMAZON_COVER_EXCLUSIONS = {
    "0525657320",  # The Art Thief (9780525657323) — Amazon returns a handwritten note.
}


# Verified Penguin Random House covers, keyed by the reading log's ISBN.
# The right-hand ISBN may be a different edition of the same book.
PRH_COVER_ISBNS = {
    "9781955876117": "9780743273565",  # The Great Gatsby
    "9781035056286": "9780385548533",  # London Falling
    "9780063450455": "9780063450455",  # The Final Score
    "9781529445367": "9781668200551",  # Lázár
    "9780349725673": "9780385550505",  # Cool Machine
    "9781836431480": "9781836431473",  # Fruit Fly
    "9781399835015": "9781399835015",  # Country People
    "9780316595643": "9780316595643",  # If Anyone Builds It, Everyone Dies
    "9780802167194": "9780802167194",  # John of John
    "9780593803523": "9780593803523",  # Dèy
    "9781804271049": "9781804271049",  # Perfection
}


def _to_isbn10(isbn):
    """Return the ISBN-10 for a normalized ISBN, or None if unavailable."""
    if len(isbn) == 10:
        body = isbn[:9]
    elif len(isbn) == 13 and isbn.startswith("978"):
        total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(isbn))
        if total % 10:
            return None
        body = isbn[3:12]
    else:
        return None

    total = sum(int(d) * weight for d, weight in zip(body, range(10, 1, -1)))
    check = (-total) % 11
    result = body + ("X" if check == 10 else str(check))
    if len(isbn) == 10 and isbn != result:
        return None
    return result


def get_book_cover(isbn, output_dir="covers"):
    """Return a cached or downloaded JPEG path, or None if no cover is found."""
    isbn = re.sub(r"[^0-9Xx]", "", str(isbn)).upper()

    if not re.fullmatch(r"[0-9]{9}[0-9X]|[0-9]{13}", isbn):
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{isbn}.jpg"

    # Use cached image if available
    if output_path.exists():
        return output_path

    def download_image(url):
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()

            img = Image.open(BytesIO(r.content)).convert("RGB")

            # Reject placeholder or tiny images
            if img.width < 50 or img.height < 50:
                return False

            img.save(output_path, "JPEG", quality=95)
            return True

        except (requests.RequestException, OSError):
            return False

    if isbn in PRH_COVER_ISBNS:
        if download_image(f"https://images.penguinrandomhouse.com/cover/{PRH_COVER_ISBNS[isbn]}"):
            return output_path

    isbn10 = _to_isbn10(isbn)
    if isbn10 and isbn10 not in AMAZON_COVER_EXCLUSIONS:
        url = f"https://images-na.ssl-images-amazon.com/images/P/{isbn10}.01.LZZZZZZZ.jpg"
        if download_image(url):
            return output_path

    # Open Library
    url = (
        f"https://covers.openlibrary.org/b/isbn/"
        f"{isbn}-L.jpg?default=false"
    )

    if download_image(url):
        return output_path

    # Google Books
    try:
        r = requests.get(
            "https://www.googleapis.com/books/v1/volumes",
            params={"q": f"isbn:{isbn}"},
            timeout=15
        )
        r.raise_for_status()

        for item in r.json().get("items", []):
            links = item.get("volumeInfo", {}).get("imageLinks", {})

            for size in ["extraLarge", "large", "medium",
                         "small", "thumbnail", "smallThumbnail"]:
                if size in links:
                    url = links[size].replace("http:", "https:", 1)

                    if download_image(url):
                        return output_path

    except requests.RequestException:
        pass

    return None


COVER_EDITIONS = {
    "9798217197453": "9781399835015",  # Country People
    "9780316601115": "9780316595643",  # If Anyone Builds It, Everyone Dies
    "9780753518144": "9780876852637",  # Factotum
    "9780316323703": "9780316575201" # Rebecca
}


def _load_row_covers(isbns, height):
    if height <= 0:
        raise ValueError("Height must be positive.")

    images = []
    for isbn in isbns:
        key = re.sub(r"[^0-9Xx]", "", str(isbn)).upper()
        path = get_book_cover(COVER_EDITIONS.get(key, key))
        if path is None:
            warnings.warn(f"Skipping missing cover for ISBN {isbn}", stacklevel=2)
            continue
        try:
            with Image.open(path) as cover:
                width = max(1, round(cover.width * height / cover.height))
                images.append(cover.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
        except OSError as exc:
            warnings.warn(f"Skipping unreadable cover for ISBN {isbn}: {exc}", stacklevel=2)

    if not images:
        raise ValueError("No covers available for the supplied ISBNs.")

    return images


def _layout_row(images, spacing):
    if spacing < 0:
        raise ValueError("Spacing must be nonnegative.")
    width = sum(image.width for image in images) + spacing * (len(images) - 1)
    row = Image.new("RGBA", (width, images[0].height))
    x = 0
    for image in images:
        row.paste(image, (x, 0))
        x += image.width + spacing
    return row


def create_cover_row(isbns, output_path="top-books.png", *, height=540, spacing=36):
    """Save a single transparent PNG and return the Pillow image."""
    row = _layout_row(_load_row_covers(isbns, height), spacing)
    row.save(output_path, format="PNG")
    return row


def create_cover_rows(isbns, rows=1, *, prefix=None, height=540, spacing=36, title=None):
    """Save one JPEG with an optional centered title above the ordered covers."""
    if not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer.")
    images = _load_row_covers(isbns, height)
    rows = min(rows, len(images))
    per_row, extra = divmod(len(images), rows)
    result = []
    start = 0
    for number in range(1, rows + 1):
        stop = start + per_row + (1 if number <= extra else 0)
        row = _layout_row(images[start:stop], spacing)
        result.append(row)
        start = stop

    # Centering splits one extra gap between the left and right margins.
    width = max(row.width for row in result) + spacing
    header = 0
    if title:
        size = max(1, round(height * 0.13))
        font_path = Path(__file__).parent / "fonts/CormorantGaramond/CormorantGaramond.ttf"
        font = ImageFont.truetype(str(font_path), size)
        font.set_variation_by_axes([700])
        available = width * 0.92
        if font.getlength(title) > available:
            font = font.font_variant(size=max(1, int(size * available / font.getlength(title))))
            font.set_variation_by_axes([700])
        left, top, right, bottom = font.getbbox(title)
        padding = round(height * 0.09)
        header = bottom - top + 2 * padding
    total_height = header + rows * height + (rows - 1) * spacing + spacing // 2
    composite = Image.new("RGB", (width, total_height), fill_color)
    if title:
        ImageDraw.Draw(composite).text(
            ((width - right - left) // 2, padding - top), title, font=font, fill="#243448"
        )
    for index, row in enumerate(result):
        position = ((width - row.width) // 2, header + index * (height + spacing))
        composite.paste(row, position, row.getchannel("A"))
    composite.save(f"{prefix or 'cover_row'}.jpg", quality=95, subsampling=0)
    return composite


def download_file(url, output_path):
    r = requests.get(url, stream=True)
    with open(output_path, "wb") as file:
        for chunk in r.iter_content(chunk_size=8192):
            file.write(chunk)
    return output_path


def download_cover(isbn, size="M", name=None, folder="covers"):
    url = f"https://covers.openlibrary.org/b/isbn/{isbn}-{size}.jpg"
    if name is None:
        name = isbn
    if folder:
        Path(folder).mkdir(exist_ok=True)
        file_path = Path(folder) / f"{name}-{size}.jpg"
    else:
        file_path = f"{name}-{size}.jpg"
    return download_file(url, file_path)


def download_images(book_titles, book_isbns):
    cover_files = []
    # books['Date Read'] = pd.to_datetime(books['Date Read'])
    for title, isbn in zip(book_titles, book_isbns):
        # for ix, row in books.query("`Exclusive Shelf` == 'read' & `Date Read`.dt.year == @YEAR_OF_ANALYSIS").sort_values('Date Read', ascending=True).iterrows():
        name = (
            title.split(":")[0]
            .split("(")[0]
            .strip()
            .replace("The", "")
            .strip()
            .lower()
            .replace(" ", "-")
        )
        if title in override_images:
            file = download_file(override_images[title], f"{name}.jpg")
        else:
            file = download_cover(isbn, name=name, size="M")
        if file is None:
            continue
        if Path(file).stat().st_size < 100:
            print(f"Error downloading cover for {name} - {isbn}")
            Path(file).unlink()
        else:
            cover_files.append(str(file))
    return cover_files


def resize_image(cover_path):
    output_size = (180, 270)
    Path(modified_covers_output_folder).mkdir(exist_ok=True)
    img = Image.open(cover_path)
    output_path = modified_covers_output_folder + "/" + Path(cover_path).name
    w, h = img.size
    ratio = w / h
    if ratio > 0.85:
        ImageOps.fit(img, output_size).save(output_path)
    else:
        if h <= 270:
            ImageOps.pad(img, output_size, color=fill_color).save(output_path)
        else:
            ImageOps.fit(img, output_size).save(output_path)
    return output_path


def merge_images(files, horizontal=True):
    """Merge list images into single row of images, displayed side by side
    :param list of files: path first image file
    :return: the merged Image object
    """
    background_color = (255, 255, 255, 0)
    img = []
    w = []
    h = []
    for f in files:
        if not isinstance(f, Image.Image):
            image = Image.open(f)
        else:
            image = f
        img.append(image)
        (width, height) = image.size
        w.append(width)
        h.append(height)

    if horizontal:
        result_width = sum(w)
        result_height = min(h)
    else:
        result_width = max(w)
        result_height = sum(h)

    result = Image.new("RGB", (result_width, result_height), color=background_color)
    for ix, image in enumerate(img):
        if horizontal:
            width = sum(w[:ix])
            result.paste(im=image, box=(width, 0))
        else:
            height = sum(h[:ix])
            result.paste(im=image, box=(0, height))
    return result


def create_composite(name: str, files_images: list, cols: int):
    rows = []
    for row in range(math.ceil(len(files_images) / cols)):
        fls = files_images[cols * row : cols * row + cols]
        if len(fls) > 0:
            rows.append(merge_images(fls, True))
    out = merge_images(rows, False)
    out.save(name)
    return out


def create_composite_images(image_files, variant_name="", column_set=range(4, 10)):
    """Use only the supplied images, in order, skipping missing files."""
    available = []
    for index, image in enumerate(image_files, start=1):
        if not isinstance(image, Image.Image) and (pd.isna(image) or not Path(image).is_file()):
            warnings.warn(f"Skipping missing cover at position {index}: {image}", stacklevel=2)
            continue
        available.append(image)
    if not available:
        return

    for c in column_set:
        create_composite(f"composite-{c}c{variant_name}.png", available, c)
        blanks = [Image.new("RGB", output_size, fill_color) for _ in range(-len(available) % c)]
        create_composite(f"composite-filled-{c}c{variant_name}.png", available + blanks, c)


# covers = download_images(book_titles, book_isbns)
# cover_files_modified = [resize_image(c) for c in covers]
# create_composite_images(cover_files_modified)
# # remove a book (or 2) if you want to get a grid without missing spots....
# cover_files_modified_reduced = cover_files_modified.copy()
# cover_files_modified_reduced.remove("modified_covers/white-darkness-M.jpg")
# create_composite_images(cover_files_modified_reduced, "-36")
