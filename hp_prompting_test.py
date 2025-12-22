import random

MEDIUM_TAGS = "photograph, (photorealistic:1.4)" 
QUALITY_TAGS = "best quality, masterpiece, ultra high res, 8k uhd, (film grain:1.1), 85mm lens"

GENDER_TYPES = [
    {
        "type": "female",
        "subject": "1girl, female student, witch",
        # Report: "pleated skirt" và "knee-high socks" để kích hoạt đồng phục nữ
        "clothing_base": "pleated skirt, knee-high socks, mary janes shoes",
        # Report: Cần negative prompt mạnh về sự gợi cảm
        "negative_add": "cleavage, crop top, sexy, makeup",
    },
    {
        "type": "male",
        "subject": "1boy, male student, wizard",
        # Report: "trousers", "slacks" để tránh cross-dressing artifact
        "clothing_base": "trousers, slacks, black pants, leather shoes",
        # Report: Thêm texture da để tránh mặt quá láng mịn
        "extra_traits": "(rough skin:0.8), stubble, detailed skin texture",
        "negative_add": "skirt, dress, feminine features",
    }
]

GENDER_PROMPTS = [g["subject"] for g in GENDER_TYPES]

AGE_GROUPS = [
    {"name": "First Year", "tag": "child, 11 years old, young girl, loose robes"},
    {"name": "Teenager", "tag": "teenager, 15 years old, average build"},
    {"name": "Young Adult", "tag": "young adult, 18 years old, prefect badge, mature"},
]

AGE_PROMPTS = [a["tag"] for a in AGE_GROUPS]

FACIAL_ARCHETYPES = [
    # Nhóm Thân thiện/Hufflepuff
    "round face, chubby cheeks, soft jawline, wide innocent eyes, freckles, messy hair",
    # Nhóm Sắc sảo/Slytherin
    "sharp jawline, high cheekbones, (gaunt face:0.9), narrow eyes, platinum blonde hair, pale skin",
    # Nhóm Mạnh mẽ/Gryffindor
    "square jaw, strong chin, defined features, determined eyes, windblown hair",
    # Nhóm Tri thức/Ravenclaw
    "refined features, glasses, intelligent eyes, neat hair, arched eyebrows",
]


EXPRESSIONS = [
    "gentle smile, looking at viewer", # Tích cực
    "smirk, arrogant expression, looking down", # Slytherin style
    "focused eyes, concentrating, serious face", # Đang học/Niệm chú
    "scared, terrified, screaming, pale", # Gặp Giám ngục
    "laughing, joyful, candid shot", # Sinh hoạt chung
]

# ENVIRONMENTS = [
#     "(hogwarts library:1.1), floating candles, ancient bookshelves, spell books, warm glow",
#     "(hogwarts great hall:1.1), floating candles, long tables, castle windows, misty light",
#     "(hogwarts stone corridor:1.1), gothic arches, torches, mist, enchanted atmosphere",
#     "(hogwarts classroom:1.1), potion bottles, spell books, chalkboard, dim candles",
# ]
ENVIRONMENTS = [
    # Gryffindor
    {
        "loc": "(Gryffindor common room:1.3), cozy fireplace, red velvet armchairs, tapestries",
        "light": "warm lighting, firelight, golden hour, cozy atmosphere"
    },
    # Slytherin (Report: Dùng noise offset/chiaroscuro)
    {
        "loc": "(Slytherin dungeon:1.3), stone walls, underwater windows, black leather sofas",
        "light": "cold lighting, dimly lit, green ambient light, volumetric fog, chiaroscuro"
    },
    # Ravenclaw
    {
        "loc": "(Ravenclaw tower:1.3), ancient library, bookshelves, astronomy equipment, blue carpet",
        "light": "natural light, airy, moonlight, starry ceiling, soft shadows"
    },
    # Hufflepuff
    {
        "loc": "(Hufflepuff basement:1.3), rustic wooden beams, hanging plants, round windows",
        "light": "sun rays, bright, warm atmosphere, inviting"
    },
    # General Hogwarts
    {
        "loc": "(Great Hall:1.2), floating candles, magical ceiling, long wooden tables",
        "light": "cinematic lighting, misty light, candle light"
    },
    {
        "loc": "(Forbidden Forest:1.2), twisted trees, fog, mist, dark forest",
        "light": "dim lighting, spooky, rim lighting, backlight"
    }
]


GLASSES_PROMPTS = [
    "no glasses",
    "wearing glasses",
]


# CHARACTER_PROMPTS = [
#     "british woman, pale skin, round face, chubby cheeks, ginger braided hair",
#     "scottish woman, freckles, sharp oval face, high cheekbones, blonde ponytail",
#     "mixed race woman, olive skin, square jaw, intense eyes, messy brown curly hair",
#     "french woman, heart shaped face, pointed chin, large eyes, straight black bob hair",
#     "scandinavian woman, bright skin, long face, narrow eyes, platinum blonde hair",
# ]


# CAMERA_ANGLES = [
#     "looking at viewer, front view, depth of field",
#     "looking away, profile view, bokeh",
#     "(from below:1.3), low angle, dynamic pose",
#     "(dutch angle:1.2), action shot, wind blowing",
#     "close up portrait, focus on eyes",
# ]

CAMERA_ANGLES = [
    "cowboy shot, (best for showing outfit and face)", 
    "(close up:1.2), macro shot, detailed eyes",
    "(from below:1.3), low angle, worm's eye view, majestic",
    "dutch angle, dynamic action shot",
    "depth of field, bokeh background, focus on character",
]


# HOGWARTS_HOUSES = [
#     {
#         "name": "Gryffindor",
#         "trigger": "hogwarts school uniform, (red and gold striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
#     },
#     {
#         "name": "Slytherin",
#         "trigger": "hogwarts school uniform, (green and silver striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
#     },
#     {
#         "name": "Ravenclaw",
#         "trigger": "hogwarts school uniform, (blue and bronze striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
#     },
#     {
#         "name": "Hufflepuff",
#         "trigger": "hogwarts school uniform, (yellow and black striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
#     },
# ]
HOGWARTS_HOUSES = [
    {
        "name": "Gryffindor",
        # Gryffindor là default nên trọng số tie thấp hơn chút cũng được
        "trigger": "(Gryffindor school uniform:1.1), (red and gold striped necktie:1.2), gryffindor emblem on chest, red lining robe, gray vest, white shirt",
    },
    {
        "name": "Slytherin",
        # Report: Cần trọng số cao hơn (1.3) cho cà vạt để ghi đè màu đỏ mặc định
        "trigger": "(Slytherin school uniform:1.1), (green and silver striped necktie:1.3), slytherin emblem on chest, green lining robe, gray vest, white shirt",
    },
    {
        "name": "Ravenclaw",
        "trigger": "(Ravenclaw school uniform:1.1), (blue and bronze striped necktie:1.2), ravenclaw emblem on chest, blue lining robe, gray vest, white shirt",
    },
    {
        "name": "Hufflepuff",
        "trigger": "(Hufflepuff school uniform:1.1), (yellow and black striped necktie:1.2), hufflepuff emblem on chest, yellow lining robe, gray vest, white shirt",
    },
]


HP_NEGATIVE_PROMPT = (
    "(worst quality, low quality:1.4), (zombie, sketch, interlocked fingers, comic), "
    "bad anatomy, deformed, disfigured, extra limbs, missing limbs, "
    "floating limbs, disconnected limbs, mutation, mutated, ugly, disgusting, "
    "blurry, watermark, text, logo, artist name, signature, "
    "modern clothes, jeans, t-shirt, crop top, cleavage, sexy, nsfw, (2girls:1.3), (multiple people:1.3)"
)


def make_random_hp_prompt(*, rng=random) -> dict:
    gender = rng.choice(GENDER_TYPES)
    age = rng.choice(AGE_GROUPS)
    house = rng.choice(HOGWARTS_HOUSES)
    face = rng.choice(FACIAL_ARCHETYPES)
    glass = rng.choice(GLASSES_PROMPTS)
    expression = rng.choice(EXPRESSIONS)
    angle = rng.choice(CAMERA_ANGLES)

    if rng.random() > 0.6:
        env = next((e for e in ENVIRONMENTS if house["name"] in e["loc"]), rng.choice(ENVIRONMENTS))
    else:
        env = rng.choice(ENVIRONMENTS)

    segment_anchor = f"{MEDIUM_TAGS}, {gender['subject']}, {age['tag']}"

    extra_traits = f", {gender['extra_traits']}" if 'extra_traits' in gender else ""
    segment_appearance = f"{face}, {extra_traits}, {glass}, {expression}"

    segment_attire = f"(wizard robe:1.1), {house['trigger']}, {gender['clothing_base']}, house crest badge"

    segment_action = f"holding magic wand, {angle}"

    segment_env = f"{env['loc']}, {env['light']}"

    segment_quality = QUALITY_TAGS

    final_prompt = f"{segment_anchor}, {segment_appearance}, {segment_attire}, {segment_action}, {segment_env}, {segment_quality}"

    final_negative = f"{HP_NEGATIVE_PROMPT}, {gender['negative_add']}"

    return {
        "positive": final_prompt,
        "negative": final_negative,
        "metadata": {
            "house": house["name"],
            "gender": gender["type"],
            "age": age["name"]
        }
    }
