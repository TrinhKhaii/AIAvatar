import random


CHARACTER_PROMPTS = [
    "british woman, pale skin, round face, chubby cheeks, ginger braided hair",
    "scottish woman, freckles, sharp oval face, high cheekbones, blonde ponytail",
    "mixed race woman, olive skin, square jaw, intense eyes, messy brown curly hair",
    "french woman, heart shaped face, pointed chin, large eyes, straight black bob hair",
    "scandinavian woman, bright skin, long face, narrow eyes, platinum blonde hair",
]


ENVIRONMENTS = [
    "(hogwarts library:1.1), floating candles, ancient bookshelves, spell books, warm glow",
    "(hogwarts great hall:1.1), floating candles, long tables, castle windows, misty light",
    "(hogwarts stone corridor:1.1), gothic arches, torches, mist, enchanted atmosphere",
    "(hogwarts classroom:1.1), potion bottles, spell books, chalkboard, dim candles",
]


CAMERA_ANGLES = [
    "looking at viewer, front view, depth of field",
    "looking away, profile view, bokeh",
    "(from below:1.3), low angle, dynamic pose",
    "(dutch angle:1.2), action shot, wind blowing",
    "close up portrait, focus on eyes",
]


HOGWARTS_HOUSES = [
    {
        "name": "Gryffindor",
        "trigger": "hogwarts school uniform, (red and gold striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
    },
    {
        "name": "Slytherin",
        "trigger": "hogwarts school uniform, (green and silver striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
    },
    {
        "name": "Ravenclaw",
        "trigger": "hogwarts school uniform, (blue and bronze striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
    },
    {
        "name": "Hufflepuff",
        "trigger": "hogwarts school uniform, (yellow and black striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves",
    },
]


HP_NEGATIVE_PROMPT = (
    "(worst quality, low quality:1.4), (zombie, sketch, interlocked fingers, comic), "
    "bad anatomy, deformed, disfigured, extra limbs, missing limbs, "
    "floating limbs, disconnected limbs, mutation, mutated, ugly, disgusting, "
    "blurry, watermark, text, logo, artist name, signature, "
    "modern clothes, jeans, t-shirt, crop top, cleavage, sexy, nsfw, (2girls:1.3), (multiple people:1.3)"
)


def make_random_hp_prompt(*, rng=random) -> tuple[str, str]:
    house = rng.choice(HOGWARTS_HOUSES)
    char_desc = rng.choice(CHARACTER_PROMPTS)
    angle = rng.choice(CAMERA_ANGLES)
    environment = rng.choice(ENVIRONMENTS)

    quality = "best quality, masterpiece, photorealistic, 8k, raw photo, detailed skin, (film grain:1.1)"
    hp_triggers = "(hp harry potter apparel:1.2), (hogwarts student:1.2), (wizard robe:1.1), house crest badge, wand in hand"
    subject = "1girl, solo, (solo:1.5), (single person:1.2), (upper body:1.2), looking at viewer, mild smile, holding magic wand"

    final_prompt = (
        f"{quality}, {hp_triggers}, {house['trigger']}, "
        f"{subject}, {char_desc}, {angle}, {environment}, depth of field, bokeh, soft lighting"
    )
    return final_prompt, house["name"]

