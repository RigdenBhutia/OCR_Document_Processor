# ── Module 4: Layout Understanding ────────────────────────────
# Groups OCR words into lines using Y coordinates,
# then divides the page into header, body and footer sections.


def get_word_y_center(box: list) -> float:
    """
    Gets the vertical center point of a bounding box.
    Box has 4 corners: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    We average the Y values of all 4 corners to get center Y.
    """
    y_values = [point[1] for point in box]
    return sum(y_values) / len(y_values)


def get_word_x_start(box: list) -> float:
    """
    Gets the leftmost X coordinate of a bounding box.
    Used to sort words left to right within a line.
    """
    x_values = [point[0] for point in box]
    return min(x_values)


def group_words_into_lines(words: list, boxes: list, threshold: int = 15) -> list:
    """
    Groups words into lines based on Y coordinate proximity.

    threshold = how many pixels difference is allowed for words
                to be considered on the same line.
                15px works well for most documents.

    Returns a list of lines, where each line is a list of words
    sorted left to right.
    """

    if not words or not boxes:
        return []

    # pair each word with its box and Y center
    word_data = []
    for word, box in zip(words, boxes):
        y_center = get_word_y_center(box)
        x_start  = get_word_x_start(box)
        word_data.append({
            "word":     word,
            "box":      box,
            "y_center": y_center,
            "x_start":  x_start
        })

    # sort all words by Y coordinate (top to bottom)
    word_data.sort(key=lambda w: w["y_center"])

    # group words into lines
    lines     = []
    used      = [False] * len(word_data)

    for i, anchor in enumerate(word_data):
        if used[i]:
            continue

        # start a new line with this word
        current_line = [anchor]
        used[i]      = True

        # find all other words on the same line
        for j, candidate in enumerate(word_data):
            if used[j]:
                continue

            # if Y centers are close enough → same line
            if abs(candidate["y_center"] - anchor["y_center"]) <= threshold:
                current_line.append(candidate)
                used[j] = True

        # sort words in this line left to right by X coordinate
        current_line.sort(key=lambda w: w["x_start"])

        # extract just the words (not the full dict)
        lines.append([w["word"] for w in current_line])

    print(f"[Layout] Grouped {len(words)} words into {len(lines)} lines")
    return lines


def split_into_sections(lines: list) -> dict:
    """
    Divides lines into header, body and footer based on position.

    Simple rule:
      top 20%    → header  (title, logo, company name)
      middle 70% → body    (main content, fields, values)
      bottom 10% → footer  (signatures, page numbers)
    """

    if not lines:
        return {"header": [], "body": [], "footer": []}

    total_lines = len(lines)

    header_end  = max(1, int(total_lines * 0.20))  # top 20%
    footer_start= max(1, int(total_lines * 0.90))  # bottom 10%

    header  = lines[:header_end]
    body    = lines[header_end:footer_start]
    footer  = lines[footer_start:]

    print(f"[Layout] Sections → header: {len(header)} lines, body: {len(body)} lines, footer: {len(footer)} lines")

    return {
        "header": header,
        "body":   body,
        "footer": footer
    }


def understand_layout(words: list, boxes: list) -> dict:
    """
    Main layout function.
    Takes words and boxes from OCR output.
    Returns lines and sections.
    """

    # Step 1 — group words into lines
    lines = group_words_into_lines(words, boxes)

    # Step 2 — split lines into sections
    sections = split_into_sections(lines)

    return {
        "lines":    lines,
        "sections": sections
    }