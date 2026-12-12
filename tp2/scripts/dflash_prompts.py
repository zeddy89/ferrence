"""Additional chat-formatted prompts for the single-user DFlash tests."""

CODING = {
    "parser": (
        'Write a Python function parse_duration(s) handling combinations like 2h12m and 450ms using '
        'an integer millisecond result. Return code only.'
    ),
    "list": (
        'Implement a nonrecursive merge of two sorted linked lists in Go. Only supply the types, '
        'the function and three small test cases.'
    ),
    "ts": (
        'Write a TypeScript function to debounce an async operation with cancellation, plus a usage '
        'example.'
    ),
    "regex": (
        'Implement an IPv4 validator in Python without imports. Include boundary tests.'
    ),
    "csv": (
        'In Rust implement a small CSV line parser that understands escaped double quotes and empty '
        'columns. Return the function only.'
    ),
    "css": (
        'Implement an accessible two-column layout in HTML and CSS that stacks on narrow screens. '
        'No JavaScript.'
    ),
    "diff": (
        'Write a unified diff changing this class to a frozen dataclass with typing and keeping its '
        'existing behavior.\n'
        'class Page:\n'
        '    def __init__(self, count, url):\n'
        '        self.count = count\n'
        '        self.url = url\n'
        '    def summary(self):\n'
        "        return f'{self.count} items on {self.url}'\n"
    ),
    "join": (
        "Write a SQL query in SQLite using a window function to get each team's last 3 purchases by "
        'timestamp, breaking ties by id. The schema is purchases(id, team, price, created_at).'
    ),
    "queue": (
        'Explain with a short Python example how an asyncio.Queue with a bounded size applies '
        'backpressure.'
    ),
    "readme": (
        'Write a README with installation notes, two examples and an options table for a fictional '
        'command line image resizer named sketchresize.'
    ),
}

CONVERSATION = {
    "bake": (
        'Why does sandwich bread sometimes sink after baking? Give me a troubleshooting checklist '
        'for the next loaf.'
    ),
    "party": (
        'Help me plan a picnic for 10 people with no access to electricity. Include the shopping '
        'list and the schedule for the day.'
    ),
    "dialog": (
        'Write a scene in dialogue only between a retired lighthouse keeper and a visiting '
        'geologist. They find a box of old camera negatives.'
    ),
    "email": (
        'Draft a neighborly handwritten note asking if we can borrow three folding chairs for the '
        'weekend. Offer to pick them up and return them.'
    ),
    "moon": (
        'Explain to a 10-year-old why the Moon has phases. Include a demonstration with a ball and '
        'a lamp.'
    ),
    "bike": (
        'Compare a folding bike with a cargo bike for the daily school run and errands, including '
        'how the storage space affects the choice.'
    ),
    "grid": (
        'Create a seven-day practice schedule for a beginner pianist in a Markdown table. Allow one '
        'rest day.'
    ),
    "plant": (
        'An urban balcony is narrow and gets four hours of light. Suggest a layout for herbs in '
        'pots and explain the tradeoffs.'
    ),
    "jsoncheck": (
        'Output only a valid JSON array with five objects for bookstore branches in different '
        'imaginary cities. Each object must use exactly these keys: id, city, open. Make id an '
        'integer from 1 to 5 in order and open a boolean.'
    ),
    "numbers": (
        'Calculate 53 times 19 and then subtract 27. Start the answer with the final integer, '
        'followed by a short explanation of your mental math.'
    ),
}

# Stress repetition with raw completions independent of the main suite.
GUIDES = {
    "fungi": "woodland fungi of the southern Appalachians\n\nChapter 1. After the rain",
    "bats": "bats of the Sonoran Desert\n\nChapter 4. Night flight",
    "reefs": "coral reefs in the Red Sea\n\nChapter 1. At the water's edge",
    "moss": "peat bogs in the Scottish Highlands\n\nChapter 5. Beneath the moss",
    "islands": "the volcanic islands of the Atlantic Ocean\n\nChapter 3. A young island",
    "birds": "the first birds of the Arctic spring\n\nChapter 7. The migration north",
    "dunes": "the dunes of Lake Michigan\n\nChapter 1. Moving sand",
    "alpine": "alpine plants of the Himalayas\n\nChapter 2. The treeline",
    "delta": "migratory fish of the Mississippi Delta\n\nChapter 2. A changing river",
    "jungle": "forest animals of Central America\n\nChapter 3. The forest floor",
    "estuaries": "the estuaries of the Bay of Bengal\n\nChapter 4. Where waters meet",
    "grass": "the tall grass prairie\n\nChapter 1. Waiting for spring",
}
PROSE = {
    **{k: "A field guide to " + v + "\n\n" for k, v in GUIDES.items()},
    "letter": "Dear June,\n\nI found the notebook you lost on the train. The last page was still wet. ",
    "repair": "The first rule of fixing an old clock is to listen to it. When I was twelve, ",
    "glass": "A brief history of glassmaking\n\nThe furnace was already hot before the sun came up. ",
    "lunar": "By the second month of the expedition, our little lunar garden had started to flower. ",
    "ocean": "From a distance, the ships appeared to be sailing straight up the face of the wave. ",
    "music": "Tuning a school piano is a strange way to spend a Saturday morning. ",
    "journey": "On the third morning of my journey across the Alps, the fog finally lifted. ",
    "snow": "Snow has a sound of its own, even when it falls on an empty railway platform. ",
    "tea": "In the back of a small tea shop, between the river and the old schoolhouse, ",
    "bridge": "By the time Rosa reached the halfway point on the bridge, the ferry had vanished. ",
    "orchard": "Learning to care for an orchard takes patience. In the first year, ",
    "sunset": "For seven nights in a row, the sun set twice over the small town of Marshfeld. ",
}
