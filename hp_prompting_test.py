import random

MEDIUM_TAGS = "photograph, (photorealistic:1.4)" 
QUALITY_TAGS = "(portrait:1.1), head and shoulders shot, best quality, masterpiece, ultra high res, 8k uhd, film grain"

GENDER_TYPES = [
    # {
    #     "type": "female",
    #     "subject": "1girl, female student, witch, long hair",
    #     "clothing_base": "white shirt, tie", 
    #     "negative_add": "cleavage, crop top, sexy, makeup",
    # },
    {
        "type": "male",
        "subject": "man ,1boy, male student, wizard, short hair",
        "clothing_base": "white shirt, tie",
        "extra_traits": "(rough skin:0.8), stubble, detailed skin texture",
        "negative_add": "feminine features",
    }
]

 
GENDER_PROMPTS = [g["subject"] for g in GENDER_TYPES]

# AGE_GROUPS = [
#     {"name": "First Year", "tag": "child, 11 years old, young girl, loose robes"},
#     {"name": "Teenager", "tag": "teenager, 15 years old, average build"},
#     {"name": "Young Adult", "tag": "young adult, 18 years old, prefect badge, mature"},
# ]

AGE_GROUPS = [
    # 1. Trẻ em/Năm nhất (11 tuổi): Mặt búng ra sữa, áo hơi rộng
    {"name": "First Year", "tag": "child, 11 years old, baby face, round eyes, innocent look, (loose oversized robes:1.2)"},

    # 2. Thiếu niên (14-15 tuổi): Giai đoạn dậy thì
    {"name": "Teenager", "tag": "teenager, 15 years old, adolescence, average build, energetic look"},

    # 3. Thanh niên/Năm cuối (18 tuổi): Trưởng thành, ra dáng huynh trưởng
    {"name": "Senior Student", "tag": "young adult, 18 years old, mature student, prefect badge, sharp features"},

    # 4. Người lớn/Giáo sư trẻ (30 tuổi): Chững chạc
    {"name": "Young Professor", "tag": "adult, 30 years old, mature, serious look, sophisticated, teacher vibe"},

    # 5. Trung niên (45-50 tuổi): Bắt đầu có nếp nhăn, nghiêm khắc
    {"name": "Middle Aged", "tag": "middle aged, 50 years old, (wrinkles:0.8), stern expression, detailed aged skin, professor"},

    # 6. Người già/Hiệu trưởng (70+ tuổi): Tóc bạc, nếp nhăn sâu, thông thái
    {"name": "Elderly Master", "tag": "elderly, 75 years old, very wrinkled skin, white hair, wise eyes, grandmaster wizard, weathered face"},
]

AGE_PROMPTS = [a["tag"] for a in AGE_GROUPS]

# FACIAL_ARCHETYPES = [
#     # Nhóm Thân thiện/Hufflepuff
#     "round face, chubby cheeks, soft jawline, wide innocent eyes, freckles, messy hair",
#     # Nhóm Sắc sảo/Slytherin
#     "sharp jawline, high cheekbones, (gaunt face:0.9), narrow eyes, platinum blonde hair, pale skin",
#     # Nhóm Mạnh mẽ/Gryffindor
#     "square jaw, strong chin, defined features, determined eyes, windblown hair",
#     # Nhóm Tri thức/Ravenclaw
#     "refined features, intelligent eyes, neat hair, arched eyebrows",
# ]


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
    # 1. Nhà Gryffindor (Chính)
    {
        "loc": "(Gryffindor common room:1.3), cozy fireplace, red velvet armchairs, tapestries, rug",
        "light": "warm lighting, firelight, golden hour, cozy atmosphere"
    },
    # 2. Đại Sảnh Đường (Chung)
    {
        "loc": "(Hogwarts Great Hall:1.2), floating candles, magical ceiling, long wooden tables, food feast",
        "light": "cinematic lighting, misty light, candle light, volumetric fog"
    },
    # 3. Rừng Cấm (Ngoại cảnh)
    {
        "loc": "(Forbidden Forest:1.2), twisted trees, fog, mist, dark forest, giant roots",
        "light": "dim lighting, spooky, rim lighting, backlight, moonlight"
    },
    # 4. Thư viện (Chung - Thêm vào cho đa dạng)
    {
        "loc": "(Hogwarts library:1.2), ancient bookshelves, piles of books, dust motes",
        "light": "soft lamp light, ray tracing, quiet atmosphere"
    }
]


GLASSES_PROMPTS = [
    "",
    "wearing glasses",
]


# CHARACTER_PROMPTS = [
#     "british woman, pale skin, round face, chubby cheeks, ginger braided hair",
#     "scottish woman, freckles, sharp oval face, high cheekbones, blonde ponytail",
#     "mixed race woman, olive skin, square jaw, intense eyes, messy brown curly hair",
#     "french woman, heart shaped face, pointed chin, large eyes, straight black bob hair",
#     "scandinavian woman, bright skin, long face, narrow eyes, platinum blonde hair",
# ]



CAMERA_ANGLES = [
    "(portrait focus:1.3), (three quarter view:1.3), looking at viewer",
    "(portrait focus:1.3), (chin up:1.1), slightly raised head, arrogant look",
    "(portrait focus:1.3), (chin down:1.1), slightly lowered head, deep focus",
    "(portrait focus:1.3), turning back, looking over shoulder",
]


HOGWARTS_HOUSES = [
    {
        "name": "Gryffindor",
        "trigger": (
            # Trigger chính
            "wizard robe, hogwarts school uniform, "
            # Ép màu và kiểu áo, xử lý lỗi ám tay áo trắng
            "(black robe with wide sleeves:1.3), "
            # Gryffindor Color
            "(red and gold striped necktie:1.4), red inner lining, Gryffindor emblem on chest"
        ),
    },
]

HP_NEGATIVE_PROMPT = (
    "(worst quality, low quality:1.4), (zombie, sketch, interlocked fingers, comic), "
    "bad anatomy, deformed, disfigured, extra limbs, missing limbs, "
    "floating limbs, disconnected limbs, mutation, mutated, ugly, disgusting, "
    "blurry, watermark, text, logo, artist name, signature, "
    "modern clothes, jeans, t-shirt, crop top, cleavage, sexy, nsfw, (2girls:1.3), (multiple people:1.3), (full body:1.5), (wide shot:1.5), (legs:1.5), (feet:1.5), (shoes:1.5), (boots:1.5), (socks:1.5)"
)

# HP_NEGATIVE_PROMPT = (
#     "(nsfw:1.5), (sexy:1.3), cleavage, (bare shoulders:1.5), off shoulder, sleeveless, crop top, vest, sweater, " # Cấm áo len, vai trần
#     "(worst quality, low quality:1.4), zombie, sketch, interlocked fingers, comic, bad anatomy, deformed, ugly, blurry, watermark, text, logo, "
#     "(white shirt sleeves:1.8), (visible white cuffs:1.8), short sleeves, rolled sleeves, " # Cấm tay áo sơ mi trắng peeking
#     "(full body:1.5), (legs:2.0), (shoes:2.0)" # Cấm chân
# )


def make_random_hp_prompt(*, rng=random) -> dict:
    gender = rng.choice(GENDER_TYPES)
    # age = rng.choice(AGE_GROUPS)
    house = rng.choice(HOGWARTS_HOUSES)
    # face = rng.choice(FACIAL_ARCHETYPES)
    glass = rng.choice(GLASSES_PROMPTS)
    expression = rng.choice(EXPRESSIONS)
    angle = rng.choice(CAMERA_ANGLES)

    if rng.random() > 0.6:
        env = next((e for e in ENVIRONMENTS if house["name"] in e["loc"]), rng.choice(ENVIRONMENTS))
    else:
        env = rng.choice(ENVIRONMENTS)

    segment_anchor = f"{MEDIUM_TAGS}, {gender['subject']}"

    segment_attire = f"{house['trigger']}, {gender['clothing_base']}"

    extra_traits = f", {gender['extra_traits']}" if 'extra_traits' in gender else ""

    segment_appearance = f"{extra_traits},  {expression}"


    segment_action = f"holding magic wand, {angle}, {env['loc']}, {env['light']}"

    segment_quality = QUALITY_TAGS

    final_prompt = f"{segment_anchor}, {segment_attire}, {segment_appearance}, {segment_action}, {segment_quality}"


    final_negative = f"{HP_NEGATIVE_PROMPT}, {gender['negative_add']}"

    return {
        "positive": final_prompt,
        "negative": final_negative,
        "metadata": {
            "house": house["name"],
            "gender": gender["type"]
            # "age": age["name"]
        }
    }
