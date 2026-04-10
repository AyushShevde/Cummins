
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
SEED       = 42
N_ROWS     = 15_000      # 15K is sufficient; was 50K
WS_RATE    = 0.55
OUTPUT_DIR = "."

np.random.seed(SEED)
random.seed(SEED)

# ── Platform settings ─────────────────────────────────────────────────────────
PLATFORM_DECAY_MULT = {"TikTok": 1.30, "Instagram": 1.00, "YouTube": 0.70, "Pinterest": 0.60}

PLATFORM_FORMATS = {
    "TikTok":    ["short_video", "live"],
    "Instagram": ["reel", "feed_photo", "story", "carousel"],
    "YouTube":   ["long_video", "short_video"],
    "Pinterest": ["pin", "idea_pin"],
}

FORMAT_LIFT_MULT = {
    "reel": 1.20, "short_video": 1.25, "long_video": 1.10,
    "feed_photo": 1.00, "story": 0.85, "carousel": 1.05,
    "live": 1.30, "pin": 0.90, "idea_pin": 0.95,
}

# ── Tier settings ─────────────────────────────────────────────────────────────
TIER_LAMBDA_BASE = {
    "celebrity": 0.45, "mega": 0.38, "mid": 0.31, "micro": 0.27, "nano": 0.22,
}

TIER_AUDIENCE_OVERLAP = {
    "celebrity": (0.35, 0.65),
    "mega":      (0.40, 0.72),
    "mid":       (0.48, 0.78),
    "micro":     (0.52, 0.85),
    "nano":      (0.38, 0.72),
}

TIER_ENC = {"nano": 0, "micro": 1, "mid": 2, "mega": 3, "celebrity": 4}

# ── Seasonality multiplier by product category ────────────────────────────────
CATEGORY_SEASON_MULT = {
    "bedding":        1.40, "decor":          1.50, "apparel":        1.25,
    "cookware":       1.30, "entertaining":   1.60, "home_fragrance": 1.55,
    "outdoor":        0.70, "storage":        1.10, "lighting":       1.45,
    "textiles":       1.35, "bakeware":       1.40, "barware":        1.50,
    "bedding_luxury": 1.30, "kitchen_tools":  1.20, "cleaning":       1.00,
}

SEASON_MAP = {
    1:"winter", 2:"winter", 3:"spring", 4:"spring",  5:"spring",
    6:"summer", 7:"summer", 8:"summer", 9:"fall",    10:"fall",
    11:"holiday", 12:"holiday",
}

# ── Product catalog (15 products) ─────────────────────────────────────────────
PRODUCTS = [
    {
        "product_id": "PT01", "product_name": "Cozy Blanket Warm Winter Throw",
        "product_category": "bedding", "product_price_usd": 79.95,
        "base_daily_demand": 140, "demand_std_30d": 22.0, "historical_avg_lift": 1.35,
        "desc_keywords": ["cozy","blanket","warm","winter","throw"],
        "typical_hashtags": ["#cozy","#blanket","#winter","#throwblanket"],
        "lifecycle_months": 24,
    },
    {
        "product_id": "PT02", "product_name": "Decorative Diwali Fairy Lights",
        "product_category": "decor", "product_price_usd": 49.95,
        "base_daily_demand": 60, "demand_std_30d": 9.5, "historical_avg_lift": 1.10,
        "desc_keywords": ["decorative","lights","diwali","fairy","festival"],
        "typical_hashtags": ["#diwali","#fairylights","#festivedecor","#homedecor"],
        "lifecycle_months": 12,
    },
    {
        "product_id": "PT03", "product_name": "Winter Hoodie Jacket",
        "product_category": "apparel", "product_price_usd": 129.00,
        "base_daily_demand": 95, "demand_std_30d": 14.5, "historical_avg_lift": 0.85,
        "desc_keywords": ["winter","hoodie","jacket","fashion"],
        "typical_hashtags": ["#winterfashion","#hoodie","#ootd","#jacket"],
        "lifecycle_months": 18,
    },
    {
        "product_id": "PT04", "product_name": "All-Clad Stainless Steel Cookware Set",
        "product_category": "cookware", "product_price_usd": 699.95,
        "base_daily_demand": 35, "demand_std_30d": 6.0, "historical_avg_lift": 1.60,
        "desc_keywords": ["cookware","stainless","kitchen","cooking","allclad"],
        "typical_hashtags": ["#cookware","#kitchenupgrade","#homecooking","#allclad"],
        "lifecycle_months": 36,
    },
    {
        "product_id": "PT05", "product_name": "Marble and Wood Serving Board",
        "product_category": "entertaining", "product_price_usd": 89.00,
        "base_daily_demand": 75, "demand_std_30d": 11.0, "historical_avg_lift": 1.20,
        "desc_keywords": ["marble","wood","serving","board","entertaining"],
        "typical_hashtags": ["#charcuterie","#servingboard","#entertaining","#tablescape"],
        "lifecycle_months": 30,
    },
    {
        "product_id": "PT06", "product_name": "Scented Soy Candle Set Holiday Edition",
        "product_category": "home_fragrance", "product_price_usd": 58.00,
        "base_daily_demand": 110, "demand_std_30d": 17.5, "historical_avg_lift": 1.45,
        "desc_keywords": ["candle","soy","scented","holiday","fragrance"],
        "typical_hashtags": ["#soycandle","#homedecor","#holidayvibes","#hygge"],
        "lifecycle_months": 12,
    },
    {
        "product_id": "PT07", "product_name": "Outdoor Teak Garden Dining Set",
        "product_category": "outdoor", "product_price_usd": 1299.00,
        "base_daily_demand": 18, "demand_std_30d": 4.0, "historical_avg_lift": 1.80,
        "desc_keywords": ["outdoor","teak","garden","dining","patio"],
        "typical_hashtags": ["#outdoorliving","#patiodecor","#gardenlife","#teak"],
        "lifecycle_months": 36,
    },
    {
        "product_id": "PT08", "product_name": "Modular Bamboo Storage Organizer",
        "product_category": "storage", "product_price_usd": 64.00,
        "base_daily_demand": 88, "demand_std_30d": 13.0, "historical_avg_lift": 1.05,
        "desc_keywords": ["bamboo","storage","organizer","modular","pantry"],
        "typical_hashtags": ["#organization","#pantryorganization","#bamboo","#cleaningtok"],
        "lifecycle_months": 24,
    },
    {
        "product_id": "PT09", "product_name": "Brass Arc Floor Lamp",
        "product_category": "lighting", "product_price_usd": 349.00,
        "base_daily_demand": 42, "demand_std_30d": 7.5, "historical_avg_lift": 1.55,
        "desc_keywords": ["brass","lamp","floor","arc","lighting"],
        "typical_hashtags": ["#homelighting","#floorlamp","#interiordesign","#brass"],
        "lifecycle_months": 30,
    },
    {
        "product_id": "PT10", "product_name": "Belgian Linen Duvet Cover Set",
        "product_category": "bedding_luxury", "product_price_usd": 249.00,
        "base_daily_demand": 55, "demand_std_30d": 9.0, "historical_avg_lift": 1.40,
        "desc_keywords": ["linen","duvet","belgian","bedding","luxury"],
        "typical_hashtags": ["#linenduvet","#luxurybedding","#bedroomdecor","#linen"],
        "lifecycle_months": 36,
    },
    {
        "product_id": "PT11", "product_name": "Le Creuset Dutch Oven 5.5qt",
        "product_category": "bakeware", "product_price_usd": 399.95,
        "base_daily_demand": 48, "demand_std_30d": 8.5, "historical_avg_lift": 1.70,
        "desc_keywords": ["lecreuset","dutch","oven","cast","iron"],
        "typical_hashtags": ["#lecreuset","#dutchoven","#baketok","#homecooking"],
        "lifecycle_months": 36,
    },
    {
        "product_id": "PT12", "product_name": "Crystal Wine Glass Set of 6",
        "product_category": "barware", "product_price_usd": 119.00,
        "base_daily_demand": 65, "demand_std_30d": 10.5, "historical_avg_lift": 1.25,
        "desc_keywords": ["crystal","wine","glass","bar","entertaining"],
        "typical_hashtags": ["#wineglass","#entertaining","#tablescape","#crystal"],
        "lifecycle_months": 24,
    },
    {
        "product_id": "PT13", "product_name": "Heavyweight Turkish Cotton Towel Set",
        "product_category": "textiles", "product_price_usd": 98.00,
        "base_daily_demand": 82, "demand_std_30d": 12.5, "historical_avg_lift": 1.15,
        "desc_keywords": ["turkish","cotton","towel","heavyweight","bath"],
        "typical_hashtags": ["#bathroomdecor","#towels","#turkish","#luxurybath"],
        "lifecycle_months": 24,
    },
    {
        "product_id": "PT14", "product_name": "Silicone Kitchen Utensil Set 12pc",
        "product_category": "kitchen_tools", "product_price_usd": 44.95,
        "base_daily_demand": 120, "demand_std_30d": 18.0, "historical_avg_lift": 0.95,
        "desc_keywords": ["silicone","utensil","kitchen","cooking","tools"],
        "typical_hashtags": ["#kitchentok","#cookingtools","#kitchenessentials","#silicone"],
        "lifecycle_months": 18,
    },
    {
        "product_id": "PT15", "product_name": "Eufy Robot Vacuum and Mop Combo",
        "product_category": "cleaning", "product_price_usd": 329.00,
        "base_daily_demand": 38, "demand_std_30d": 7.0, "historical_avg_lift": 1.30,
        "desc_keywords": ["robot","vacuum","mop","cleaning","eufy"],
        "typical_hashtags": ["#cleaningtok","#robovacuum","#smarthome","#cleaning"],
        "lifecycle_months": 18,
    },
]
PRODUCT_MAP = {p["product_id"]: p for p in PRODUCTS}

# ── Influencer pool (80 influencers) ─────────────────────────────────────────
def _inf(handle, tier, flw_lo, flw_hi, er_lo, er_hi, lift, platform):
    return (handle, tier, (flw_lo, flw_hi), (er_lo, er_hi), lift, platform)

INFLUENCERS = [
    # ── Celebrity (8)
    _inf("@chrissy.homes",        "celebrity", 8_000_000, 15_000_000, 0.005, 0.012, 3.20, "Instagram"),
    _inf("@luxe.by.serena",       "celebrity", 6_000_000, 12_000_000, 0.006, 0.013, 2.90, "Instagram"),
    _inf("@thehomeguru",          "celebrity", 7_000_000, 14_000_000, 0.005, 0.011, 3.50, "YouTube"),
    _inf("@domesticbliss_hq",     "celebrity", 5_000_000, 10_000_000, 0.007, 0.014, 2.60, "TikTok"),
    _inf("@cozyworldtv",          "celebrity", 9_000_000, 18_000_000, 0.004, 0.010, 3.10, "YouTube"),
    _inf("@interiorqueenofficial","celebrity", 6_500_000, 13_000_000, 0.005, 0.012, 2.75, "Instagram"),
    _inf("@chez.moi.official",    "celebrity", 7_500_000, 16_000_000, 0.006, 0.013, 3.00, "TikTok"),
    _inf("@casavibes.tv",         "celebrity", 5_500_000, 11_000_000, 0.005, 0.011, 2.50, "YouTube"),
    # ── Mega (14)
    _inf("@luxe_home_vida",      "mega", 1_500_000, 5_000_000, 0.010, 0.025, 1.80, "Instagram"),
    _inf("@thewarmhome",         "mega", 2_000_000, 4_500_000, 0.012, 0.022, 2.10, "Instagram"),
    _inf("@houseofwarm",         "mega", 3_000_000, 5_500_000, 0.014, 0.020, 2.40, "TikTok"),
    _inf("@lifestyle.lux",       "mega", 1_800_000, 4_000_000, 0.010, 0.018, 1.20, "Instagram"),
    _inf("@winterwears",         "mega", 1_200_000, 3_000_000, 0.015, 0.025, 1.50, "TikTok"),
    _inf("@athomewithava",       "mega", 1_600_000, 4_200_000, 0.011, 0.021, 1.90, "Instagram"),
    _inf("@modernhome.mag",      "mega", 2_200_000, 4_800_000, 0.012, 0.023, 2.00, "Pinterest"),
    _inf("@nestinggoals",        "mega", 1_400_000, 3_800_000, 0.013, 0.024, 1.70, "Instagram"),
    _inf("@thekitchenchronicles","mega", 1_300_000, 3_500_000, 0.014, 0.026, 1.65, "YouTube"),
    _inf("@slowliving.hq",       "mega", 1_700_000, 4_100_000, 0.011, 0.020, 1.55, "Instagram"),
    _inf("@decorholic_",         "mega", 1_100_000, 2_900_000, 0.015, 0.027, 1.45, "TikTok"),
    _inf("@homebody.forever",    "mega", 2_400_000, 5_000_000, 0.010, 0.019, 1.85, "Instagram"),
    _inf("@thecozykitchen",      "mega", 1_900_000, 4_400_000, 0.012, 0.022, 1.75, "YouTube"),
    _inf("@habitathaven",        "mega", 1_500_000, 3_700_000, 0.013, 0.023, 1.60, "Pinterest"),
    # ── Mid (22)
    _inf("@nordic.nest",      "mid", 300_000, 800_000, 0.028, 0.048, 0.95, "Instagram"),
    _inf("@decor.daily",      "mid", 400_000, 900_000, 0.030, 0.050, 1.10, "Instagram"),
    _inf("@diwali.glow",      "mid", 250_000, 700_000, 0.032, 0.055, 1.20, "TikTok"),
    _inf("@fashion.fwd99",    "mid", 350_000, 750_000, 0.025, 0.045, 0.40, "Instagram"),
    _inf("@ootd.vibes",       "mid", 280_000, 650_000, 0.030, 0.052, 0.30, "TikTok"),
    _inf("@stylehaus",        "mid", 400_000, 850_000, 0.028, 0.046, 0.35, "YouTube"),
    _inf("@kitchenlove.co",   "mid", 320_000, 780_000, 0.031, 0.051, 1.05, "Instagram"),
    _inf("@bakedwithlove",    "mid", 270_000, 720_000, 0.029, 0.049, 0.95, "YouTube"),
    _inf("@sunlit.spaces",    "mid", 310_000, 760_000, 0.030, 0.050, 1.00, "Instagram"),
    _inf("@homebysophia",     "mid", 380_000, 820_000, 0.029, 0.047, 1.08, "Pinterest"),
    _inf("@thetidyhome",      "mid", 290_000, 730_000, 0.031, 0.053, 0.92, "TikTok"),
    _inf("@morningshelf",     "mid", 260_000, 680_000, 0.033, 0.056, 1.15, "Instagram"),
    _inf("@interiorfix",      "mid", 340_000, 790_000, 0.027, 0.047, 0.88, "YouTube"),
    _inf("@casaclean_",       "mid", 270_000, 710_000, 0.032, 0.054, 0.75, "TikTok"),
    _inf("@velvetandoak",     "mid", 360_000, 800_000, 0.028, 0.048, 1.12, "Instagram"),
    _inf("@linenhouselife",   "mid", 300_000, 740_000, 0.030, 0.051, 1.18, "Pinterest"),
    _inf("@thefoodie.nest",   "mid", 420_000, 880_000, 0.027, 0.045, 0.98, "Instagram"),
    _inf("@craftedspaces",    "mid", 330_000, 770_000, 0.029, 0.049, 1.02, "YouTube"),
    _inf("@warmtones.home",   "mid", 285_000, 720_000, 0.031, 0.052, 1.06, "Instagram"),
    _inf("@thearclife",       "mid", 350_000, 800_000, 0.028, 0.047, 0.90, "TikTok"),
    _inf("@graceathome_",     "mid", 310_000, 760_000, 0.030, 0.050, 1.03, "Instagram"),
    _inf("@dailytablescape",  "mid", 270_000, 700_000, 0.032, 0.054, 1.22, "Pinterest"),
    # ── Micro (24)
    _inf("@blanket.queen",     "micro", 100_000, 250_000, 0.045, 0.075, 1.20, "Instagram"),
    _inf("@cozy.cabin.co",     "micro", 120_000, 280_000, 0.050, 0.080, 1.30, "TikTok"),
    _inf("@the.throw.life",    "micro", 90_000,  220_000, 0.048, 0.078, 1.10, "Instagram"),
    _inf("@festive.frames",    "micro", 70_000,  180_000, 0.052, 0.082, 0.80, "Instagram"),
    _inf("@minimalist.me",     "micro", 60_000,  150_000, 0.055, 0.085, 0.20, "YouTube"),
    _inf("@cozy.mornings",     "micro", 80_000,  200_000, 0.050, 0.080, 0.25, "TikTok"),
    _inf("@diwali_diaries",    "micro", 65_000,  170_000, 0.055, 0.085, 0.90, "Instagram"),
    _inf("@sundaybakes_",      "micro", 95_000,  240_000, 0.047, 0.077, 1.00, "YouTube"),
    _inf("@theplaidkitchen",   "micro", 85_000,  210_000, 0.049, 0.079, 1.05, "Instagram"),
    _inf("@woolandwick",       "micro", 72_000,  185_000, 0.052, 0.082, 0.95, "TikTok"),
    _inf("@springtablelife",   "micro", 68_000,  175_000, 0.053, 0.083, 1.00, "Pinterest"),
    _inf("@sourdough.home",    "micro", 110_000, 260_000, 0.046, 0.076, 1.15, "Instagram"),
    _inf("@homebyhazel",       "micro", 78_000,  195_000, 0.050, 0.080, 0.85, "TikTok"),
    _inf("@cottagecoredreams", "micro", 92_000,  230_000, 0.048, 0.078, 1.08, "Instagram"),
    _inf("@thriftyhome_",      "micro", 62_000,  158_000, 0.054, 0.084, 0.70, "YouTube"),
    _inf("@organizedbyellie",  "micro", 105_000, 255_000, 0.047, 0.077, 1.02, "TikTok"),
    _inf("@potteryandpines",   "micro", 75_000,  190_000, 0.051, 0.081, 1.12, "Instagram"),
    _inf("@forageandfeast",    "micro", 88_000,  218_000, 0.049, 0.079, 0.98, "Pinterest"),
    _inf("@emberlightco",      "micro", 66_000,  168_000, 0.053, 0.083, 0.88, "Instagram"),
    _inf("@thenestingplace_",  "micro", 98_000,  245_000, 0.047, 0.077, 1.10, "TikTok"),
    _inf("@hearthsidesociety", "micro", 82_000,  205_000, 0.050, 0.080, 1.05, "Instagram"),
    _inf("@kitchenwithlove",   "micro", 76_000,  192_000, 0.051, 0.081, 0.92, "YouTube"),
    _inf("@candlelitsupper",   "micro", 69_000,  178_000, 0.052, 0.082, 1.18, "Instagram"),
    _inf("@tidybydesign",      "micro", 91_000,  228_000, 0.048, 0.078, 0.82, "TikTok"),
    # ── Nano (12)
    _inf("@lights.and.love",   "nano", 10_000, 35_000, 0.070, 0.110, 0.55, "Instagram"),
    _inf("@home.aesthete",     "nano", 12_000, 40_000, 0.075, 0.115, 0.10, "TikTok"),
    _inf("@prettynest_",       "nano", 8_000,  28_000, 0.080, 0.120, 0.60, "Instagram"),
    _inf("@hyggehomeco",       "nano", 9_500,  32_000, 0.078, 0.118, 0.48, "Pinterest"),
    _inf("@morningmantleco",   "nano", 11_000, 38_000, 0.072, 0.112, 0.52, "Instagram"),
    _inf("@simplelifeathome",  "nano", 7_500,  26_000, 0.082, 0.122, 0.38, "TikTok"),
    _inf("@thewickedwick",     "nano", 10_500, 36_000, 0.071, 0.111, 0.62, "Instagram"),
    _inf("@potholderandpine",  "nano", 8_500,  29_000, 0.079, 0.119, 0.44, "YouTube"),
    _inf("@apartmentbyhannah", "nano", 13_000, 42_000, 0.073, 0.113, 0.58, "Instagram"),
    _inf("@cloverhillhome",    "nano", 9_000,  30_000, 0.077, 0.117, 0.40, "TikTok"),
    _inf("@studioapartmentco", "nano", 11_500, 39_000, 0.074, 0.114, 0.50, "Instagram"),
    _inf("@thelinenloft_",     "nano", 8_200,  27_500, 0.080, 0.120, 0.46, "Pinterest"),
]

# ── Caption templates ─────────────────────────────────────────────────────────
WS_MENTIONS = [
    "Williams-Sonoma", "williams-sonoma", "@WilliamsSonoma", "#WilliamsSonoma",
    "from Williams Sonoma", "by Williams-Sonoma", "via Williams-Sonoma",
]

CAPTIONS_WS = [
    "Absolutely obsessed with this {product} I got from {ws} 😍 Perfect for the season!",
    "Gifted by {ws} — their {product} is everything I needed this {season}.",
    "Finally upgraded my home with this stunning {product} from {ws}. 10/10 recommend!",
    "This {product} from {ws} is pure luxury. My home feels so much cozier now!",
    "Can we talk about how amazing this {product} is? Grabbed it from {ws} last week.",
    "Holiday shopping done right — {product} courtesy of {ws}. Link in bio!",
    "In love with my new {product} from {ws}. The quality is unreal!",
    "You NEED this {product} from {ws} in your home. Not negotiating 🔥",
    "My {season} home refresh starts with this {product} from {ws}. Obsessed.",
    "Partnered with {ws} to bring you my honest review of their {product}. Worth every penny!",
    "This {product} from {ws} has completely changed my {season} routine. 🙌",
    "Okay but {ws} really outdid themselves with this {product}. I'm not okay. 😭❤️",
    "If you're thinking about getting this {product} from {ws} — just do it. You won't regret it.",
    "First impressions of the {product} from {ws}: incredible quality, ships fast, looks stunning.",
    "Honestly didn't expect to love this {product} from {ws} as much as I do. Here's my honest take.",
]

CAPTIONS_NO_WS = [
    "Loving this {product} I found recently! Great quality and so comfy.",
    "Perfect {season} vibes with this {product}. What do you think?",
    "Upgraded my home setup with a new {product}. Feeling cozy!",
    "This {product} is exactly what I needed. Highly recommend!",
    "Current mood: wrapped in my {product} with a hot cup of coffee ☕",
    "Finally found the perfect {product}. My home feels complete.",
    "Couldn't resist picking up this {product}. Worth every cent.",
    "This {product} has been on my wishlist forever — finally got it!",
    "My {season} haul includes this gorgeous {product}. Obsessed 😍",
    "Anyone else impulse-bought a {product} this week? Just me? 😅",
]

def build_caption(ws_flag, product_name, post_dt):
    season = SEASON_MAP[post_dt.month]
    words  = product_name.lower().split()[:3]
    product_str = " ".join(words)
    if ws_flag:
        tmpl = random.choice(CAPTIONS_WS)
        return tmpl.format(product=product_str, ws=random.choice(WS_MENTIONS), season=season)
    tmpl = random.choice(CAPTIONS_NO_WS)
    return tmpl.format(product=product_str, season=season)

EXTRA_HASHTAGS = [
    "#homedecor","#homeinspo","#interiordesign","#lifestyle","#cozyvibes",
    "#instahome","#homestyle","#gifted","#ad","#homesweethome","#aesthetic",
    "#livingroom","#kitchendesign","#hygge","#slowliving","#hometok",
    "#decorinspo","#cleaningtok","#organizationtok","#homegoodshaul",
    "#homeaesthetic","#bedroominspo","#kitcheninspo","#designlovers",
]

def build_hashtags(ws_flag, product):
    base  = list(product["typical_hashtags"])
    extra = random.sample(EXTRA_HASHTAGS, k=random.randint(3, 6))
    tags  = base + extra
    if ws_flag and random.random() > 0.35:
        tags.append("#WilliamsSonoma")
    random.shuffle(tags)
    return tags[:random.randint(5, 12)]

# ── NLP helpers ───────────────────────────────────────────────────────────────
def keyword_score(caption_words, product_keywords):
    matches = sum(1 for w in product_keywords if w in caption_words)
    return round(matches / len(product_keywords), 4)

def hashtag_score(hashtags, product_keywords):
    if not hashtags:
        return 0.0
    matches = sum(1 for h in hashtags for w in product_keywords if w in h.lower())
    return round(min(matches / len(hashtags), 1.0), 4)

def embedding_similarity(ws_flag, kw_score, ht_score):
    if not ws_flag:
        return round(np.random.uniform(0.05, 0.22), 4)
    base = 0.4 * kw_score + 0.3 * ht_score + 0.3 * np.random.uniform(0.3, 0.7)
    return round(float(np.clip(base, 0, 0.98)), 4)

# ── Lift curve ────────────────────────────────────────────────────────────────
def compute_lift_curve(ws_flag, peak_lift, decay_lambda):
    if not ws_flag:
        return {f"lift_{t}h": 0.0 for t in [6, 24, 48, 72, 96]}
    lifts = {}
    for t in [6, 24, 48, 72, 96]:
        val = peak_lift * np.exp(-decay_lambda * (t / 24.0)) + np.random.normal(0, 0.03)
        lifts[f"lift_{t}h"] = round(float(np.clip(val, 0.0, None)), 4)
    return lifts

# ── Cyclical encoding ─────────────────────────────────────────────────────────
def cyclical(val, max_val):
    s = round(np.sin(2 * np.pi * val / max_val), 6)
    c = round(np.cos(2 * np.pi * val / max_val), 6)
    return s, c

# ── Audience fatigue ──────────────────────────────────────────────────────────
FATIGUE_TRACKER: dict = {}

def get_fatigue_score(handle, ws_flag):
    count = FATIGUE_TRACKER.get(handle, 0)
    score = round(float(np.exp(-count / 10.0)), 4)
    if ws_flag:
        FATIGUE_TRACKER[handle] = count + 1
    return score

# ── Collab history ────────────────────────────────────────────────────────────
COLLAB_HISTORY: dict = {}

def get_ws_product_collab_count(handle, product_id):
    return COLLAB_HISTORY.get((handle, product_id), 0)

def record_collab(handle, product_id):
    key = (handle, product_id)
    COLLAB_HISTORY[key] = COLLAB_HISTORY.get(key, 0) + 1

# ── Product lifecycle stage ───────────────────────────────────────────────────
def get_lifecycle_stage(post_dt, lifecycle_months):
    base = datetime(2023, 1, 1)
    months_elapsed = (post_dt.year - base.year) * 12 + (post_dt.month - base.month)
    pct = min(months_elapsed / lifecycle_months, 1.0)
    if pct < 0.15:   return "launch",   1.30
    elif pct < 0.40: return "growth",   1.15
    elif pct < 0.80: return "maturity", 1.00
    else:            return "decline",  0.75

# ── Save/share rate helpers ───────────────────────────────────────────────────
def compute_save_rate(ws_flag, emb_sim, norm_er, is_video):
    base = 0.02 + 0.04 * ws_flag + 0.03 * emb_sim + 0.02 * norm_er + 0.01 * is_video
    return round(float(np.clip(base + np.random.normal(0, 0.005), 0.005, 0.15)), 5)

def compute_share_rate(ws_flag, sentiment, platform_trending, is_video):
    base = 0.01 + 0.03 * ws_flag + 0.02 * sentiment + 0.015 * platform_trending + 0.01 * is_video
    return round(float(np.clip(base + np.random.normal(0, 0.004), 0.002, 0.12)), 5)

def compute_return_visitor_rate(ws_collab_count, audience_overlap):
    base = 0.10 + 0.02 * min(ws_collab_count, 10) + 0.15 * audience_overlap
    return round(float(np.clip(base + np.random.normal(0, 0.02), 0.05, 0.60)), 4)

# ── Hour-of-day weights (pre-computed) ────────────────────────────────────────
_HOUR_WEIGHTS = [1,1,1,1,1,1,2,3,4,4,4,3,3,3,4,4,5,6,7,6,5,4,3,2]

# ── Main generator ────────────────────────────────────────────────────────────
def generate_dataset(n=N_ROWS):
    rows = []

    base_dt   = datetime(2023, 1, 1)
    date_pool = sorted([base_dt + timedelta(days=int(d)) for d in np.random.randint(0, 1095, n)])

    # Pre-sample random arrays for speed
    rand_ws       = np.random.random(n)
    rand_inf_idx  = np.random.randint(0, len(INFLUENCERS), n)
    rand_prod_idx = np.random.randint(0, len(PRODUCTS), n)

    for i in range(n):
        if i % 2000 == 0:
            print(f"  Generating row {i:>6} / {n} ...")

        post_dt = date_pool[i]
        inf     = INFLUENCERS[rand_inf_idx[i]]
        handle, tier, flw_range, er_range, avg_past_lift, platform = inf
        product = PRODUCTS[rand_prod_idx[i]]
        pid     = product["product_id"]

        ws_flag = int(rand_ws[i] < WS_RATE)

        # ── Influencer metrics ────────────────────────────────────────────────
        followers     = int(np.random.randint(flw_range[0], flw_range[1]))
        log_followers = round(np.log10(followers), 4)
        tier_enc      = TIER_ENC[tier]

        er_base         = np.random.uniform(er_range[0], er_range[1])
        likes           = int(followers * er_base * np.random.uniform(0.60, 0.90))
        comments        = int(followers * er_base * np.random.uniform(0.10, 0.30))
        engagement_rate = round((likes + comments) / followers, 6)
        norm_er         = round(float(np.clip(engagement_rate / 0.10, 0, 1)), 4)

        post_count_90d     = random.randint(8, 80)
        ws_collab_count    = random.randint(0 if not ws_flag else 1, 20)
        days_since_last_ws = round(float(np.random.exponential(30)), 1) if ws_collab_count > 0 else 999.0

        ao_lo, ao_hi = TIER_AUDIENCE_OVERLAP[tier]
        audience_overlap_score = round(np.random.uniform(ao_lo, ao_hi), 4)
        audience_fatigue_score = get_fatigue_score(handle, ws_flag)

        ws_product_collab_count = get_ws_product_collab_count(handle, pid)
        if ws_flag:
            record_collab(handle, pid)

        # ── Post content ──────────────────────────────────────────────────────
        post_format   = random.choice(PLATFORM_FORMATS[platform])
        is_video      = int(post_format in ["short_video","long_video","reel","live"])
        caption       = build_caption(ws_flag, product["product_name"], post_dt)
        hashtags      = build_hashtags(ws_flag, product)
        caption_words = caption.lower().split()

        caption_length = len(caption)
        hashtag_count  = len(hashtags)

        kw      = keyword_score(caption_words, product["desc_keywords"])
        ht      = hashtag_score(hashtags, product["desc_keywords"])
        emb_sim = embedding_similarity(ws_flag, kw, ht)

        sentiment = round(float(np.clip(
            0.5 + 0.3 * ws_flag + 0.1 * kw + np.random.normal(0, 0.08), -1, 1)), 4)

        has_price_mention = int(any(w in caption.lower() for w in ["sale","deal","off","%","discount"]))
        has_brand_tag     = int(
            "@WilliamsSonoma" in hashtags or "#WilliamsSonoma" in hashtags
            or "Williams-Sonoma" in caption or "williams-sonoma" in caption)
        has_swipe_link = int(random.random() < (0.55 if ws_flag else 0.22))
        is_gifted      = int(ws_flag and random.random() < 0.60)

        save_rate           = compute_save_rate(ws_flag, emb_sim, norm_er, is_video)
        share_rate          = compute_share_rate(ws_flag, sentiment, np.random.uniform(0.1, 0.9), is_video)
        return_visitor_rate = compute_return_visitor_rate(ws_collab_count, audience_overlap_score)

        # ── Temporal ──────────────────────────────────────────────────────────
        hour_of_day       = random.choices(range(24), weights=_HOUR_WEIGHTS, k=1)[0]
        day_of_week       = post_dt.weekday()
        is_weekend        = int(day_of_week >= 5)
        month             = post_dt.month
        is_holiday_season = int(month in [10, 11, 12])
        days_to_holiday   = max(0, (datetime(post_dt.year, 12, 25) - post_dt).days % 365)

        hour_sin,  hour_cos  = cyclical(hour_of_day, 24)
        dow_sin,   dow_cos   = cyclical(day_of_week, 7)
        month_sin, month_cos = cyclical(month, 12)

        # ── Product features ──────────────────────────────────────────────────
        base_demand        = product["base_daily_demand"]
        demand_std         = product["demand_std_30d"]
        current_inventory  = random.randint(30, 1000)
        days_since_promo   = random.randint(7, 180)
        hist_avg_lift      = round(product["historical_avg_lift"] + np.random.normal(0, 0.04), 4)

        lifecycle_stage, lifecycle_mult = get_lifecycle_stage(post_dt, product["lifecycle_months"])

        # ── External signals ──────────────────────────────────────────────────
        google_trends = round(float(np.clip(
            40 * ws_flag * kw + 20 * is_holiday_season + 10 * emb_sim
            + np.random.normal(10, 8), 0, 100)), 1)

        competitor_posts_24h = random.randint(0, 12)

        plat_trend_base = {"TikTok": 0.55, "Instagram": 0.45, "YouTube": 0.35, "Pinterest": 0.30}[platform]
        platform_trending_score = round(float(np.clip(
            plat_trend_base + np.random.normal(0, 0.15) * (1 + 0.2 * ws_flag), 0.05, 1.0)), 4)

        if ws_flag:
            tl_base = 1.0 + (kw * 0.6 + ht * 0.3 + emb_sim * 0.5) * avg_past_lift
            traffic_lift_t0 = round(float(np.clip(tl_base + np.random.normal(0, 0.15), 1.0, 6.0)), 3)
        else:
            traffic_lift_t0 = round(np.random.uniform(0.95, 1.15), 3)

        # ── Target labels ─────────────────────────────────────────────────────
        if ws_flag:
            fmt_mult      = FORMAT_LIFT_MULT.get(post_format, 1.00)
            trust_penalty = 0.90 if is_gifted else 1.00
            cat_season    = CATEGORY_SEASON_MULT.get(product["product_category"], 1.0)
            season_boost  = 1.0 + (cat_season - 1.0) * is_holiday_season

            peak_raw = (
                avg_past_lift
                * (0.5  + 0.5  * norm_er)
                * (0.6  + 0.4  * emb_sim)
                * season_boost
                * (0.85 + 0.30 * (traffic_lift_t0 - 1.0) / 5.0)
                * fmt_mult
                * (0.80 + 0.40 * audience_overlap_score)
                * (1.0  + 0.08 * (google_trends / 100))
                * (1.0  + 0.05 * min(ws_product_collab_count, 5))
                * audience_fatigue_score
                * lifecycle_mult
                * (1.0  + 0.10 * save_rate * 10)
                * trust_penalty
            )
            peak_lift = round(float(np.clip(
                peak_raw + np.random.normal(0, 0.10), 0.10, 6.0)), 4)

            lambda_base  = TIER_LAMBDA_BASE[tier]
            plat_mult    = PLATFORM_DECAY_MULT[platform]
            decay_lambda = round(float(np.clip(
                lambda_base * plat_mult + np.random.normal(0, 0.025), 0.10, 0.90)), 4)
        else:
            peak_lift    = 0.0
            decay_lambda = 0.0

        lift_dict     = compute_lift_curve(ws_flag, peak_lift, decay_lambda)
        peak_lift_pct = round(peak_lift * 100, 2)

        audience_category_match = round(0.6 * emb_sim + 0.4 * audience_overlap_score, 4)

        rows.append({
            "post_id":                    f"P{str(i+1).zfill(5)}",
            "influencer_handle":          handle,
            "influencer_tier":            tier,
            "platform":                   platform,
            "product_id":                 pid,
            "post_timestamp":             post_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "followers_count":            followers,
            "log_followers":              log_followers,
            "follower_tier_enc":          tier_enc,
            "likes":                      likes,
            "comments":                   comments,
            "engagement_rate":            engagement_rate,
            "norm_engagement_rate":       norm_er,
            "avg_past_lift":              avg_past_lift,
            "post_count_90d":             post_count_90d,
            "ws_collab_count":            ws_collab_count,
            "days_since_last_ws_post":    days_since_last_ws,
            "audience_overlap_score":     audience_overlap_score,
            "audience_category_match":    audience_category_match,
            "audience_fatigue_score":     audience_fatigue_score,
            "ws_product_collab_count":    ws_product_collab_count,
            "ws_flag":                    ws_flag,
            "is_gifted":                  is_gifted,
            "post_format":                post_format,
            "caption":                    caption,
            "hashtags":                   "|".join(hashtags),
            "caption_length":             caption_length,
            "hashtag_count":              hashtag_count,
            "keyword_score":              kw,
            "hashtag_score":              ht,
            "embedding_similarity":       emb_sim,
            "sentiment_score":            sentiment,
            "is_video_post":              is_video,
            "has_price_mention":          has_price_mention,
            "has_brand_tag":              has_brand_tag,
            "has_swipe_link":             has_swipe_link,
            "save_rate":                  save_rate,
            "share_rate":                 share_rate,
            "return_visitor_rate":        return_visitor_rate,
            "product_name":               product["product_name"],
            "product_category":           product["product_category"],
            "product_price_usd":          product["product_price_usd"],
            "base_daily_demand":          base_demand,
            "demand_std_30d":             demand_std,
            "current_inventory":          current_inventory,
            "days_since_last_promo":      days_since_promo,
            "historical_avg_lift_pct":    hist_avg_lift,
            "lifecycle_stage":            lifecycle_stage,
            "traffic_lift_t0":            traffic_lift_t0,
            "hour_of_day":                hour_of_day,
            "day_of_week":                day_of_week,
            "is_weekend":                 is_weekend,
            "month":                      month,
            "is_holiday_season":          is_holiday_season,
            "days_to_next_holiday":       days_to_holiday,
            "hour_sin":                   hour_sin,
            "hour_cos":                   hour_cos,
            "dow_sin":                    dow_sin,
            "dow_cos":                    dow_cos,
            "month_sin":                  month_sin,
            "month_cos":                  month_cos,
            "google_trends_score":        google_trends,
            "competitor_posts_24h":       competitor_posts_24h,
            "platform_trending_score":    platform_trending_score,
            "lift_6h":                    lift_dict["lift_6h"],
            "lift_24h":                   lift_dict["lift_24h"],
            "lift_48h":                   lift_dict["lift_48h"],
            "lift_72h":                   lift_dict["lift_72h"],
            "lift_96h":                   lift_dict["lift_96h"],
            "peak_lift_pct":              peak_lift_pct,
            "decay_lambda":               decay_lambda,
        })

    return pd.DataFrame(rows)

# ── Save splits ───────────────────────────────────────────────────────────────
def save_splits(df):
    df.to_csv(f"{OUTPUT_DIR}/training_dataset_full.csv", index=False)
    print(f"  training_dataset_full.csv   — {len(df)} rows × {len(df.columns)} cols")

    post_cols = [c for c in df.columns if c not in [
        "lift_6h","lift_24h","lift_48h","lift_72h","lift_96h","peak_lift_pct","decay_lambda",
        "product_name","product_category","product_price_usd","base_daily_demand",
        "demand_std_30d","historical_avg_lift_pct",
    ]]
    df[post_cols].to_csv(f"{OUTPUT_DIR}/influencer_posts.csv", index=False)
    print(f"  influencer_posts.csv        — {len(df)} rows × {len(post_cols)} cols")

    prod_cols = [
        "product_id","product_name","product_category","product_price_usd",
        "base_daily_demand","demand_std_30d","current_inventory",
        "days_since_last_promo","historical_avg_lift_pct","lifecycle_stage",
    ]
    df[prod_cols].drop_duplicates("product_id").to_csv(
        f"{OUTPUT_DIR}/product_catalog.csv", index=False)
    print(f"  product_catalog.csv         — {df.product_id.nunique()} products")

    label_cols = [
        "post_id","product_id","ws_flag",
        "lift_6h","lift_24h","lift_48h","lift_72h","lift_96h",
        "peak_lift_pct","decay_lambda",
    ]
    df[label_cols].to_csv(f"{OUTPUT_DIR}/demand_labels.csv", index=False)
    print(f"  demand_labels.csv           — {len(df)} rows × {len(label_cols)} cols")

# ── Stats ─────────────────────────────────────────────────────────────────────
def print_stats(df):
    ws = df[df.ws_flag == 1]
    print("\n── Dataset stats ─────────────────────────────────────────")
    print(f"  Total rows        : {len(df):,}")
    print(f"  WS posts          : {len(ws):,}  ({len(ws)/len(df)*100:.1f}%)")
    print(f"  Non-WS posts      : {len(df)-len(ws):,}")
    print(f"  Products          : {df.product_id.nunique()}")
    print(f"  Influencers       : {df.influencer_handle.nunique()}")
    print(f"  Platforms         : {df.platform.value_counts().to_dict()}")
    print(f"  Post formats      : {df.post_format.value_counts().to_dict()}")
    print(f"  Date range        : {df.post_timestamp.min()[:10]} → {df.post_timestamp.max()[:10]}")
    print("\n── WS posts — lift summary ───────────────────────────────")
    for col in ["lift_6h","lift_24h","lift_48h","lift_72h","lift_96h","peak_lift_pct"]:
        v = ws[col]
        print(f"  {col:<18}: mean={v.mean():.3f}  std={v.std():.3f}  "
              f"min={v.min():.3f}  max={v.max():.3f}")
    print("\n── Tier breakdown ────────────────────────────────────────")
    for tier in ["nano","micro","mid","mega","celebrity"]:
        grp    = df[df.influencer_tier == tier]
        ws_grp = grp[grp.ws_flag == 1]
        avg_pk = ws_grp["peak_lift_pct"].mean() if len(ws_grp) else 0
        print(f"  {tier:<12} n={len(grp):>6,}  ws={len(ws_grp):>5,}  "
              f"avg_er={grp.engagement_rate.mean()*100:.2f}%  avg_peak={avg_pk:.1f}%")
    print()

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time
    t0 = time.time()
    print(f"Generating dataset (v3-optimized): {N_ROWS:,} rows | 15 products | 80 influencers\n")
    df = generate_dataset(N_ROWS)
    print("\nSaving files:")
    save_splits(df)
    print_stats(df)
    print(f"Done in {time.time()-t0:.1f}s  →  next step: feature_engineering_v3.py")

"""
Feature Engineering Pipeline v3 — Optimized (FT-Transformer Edition)
======================================================================
Changes from original v3:
  - All original logic preserved exactly
  - Added timing instrumentation per step
  - Minor: use pd.Categorical for embed maps (faster than .map on large df)

Outputs
-------
  features_ft.csv        — FT-Transformer input (numeric only, no OHE)
  embed_id_map.pkl       — integer ID maps for embedding columns
  scaler_ft.pkl          — StandardScaler fit on numeric features
  clip_bounds_ft.pkl     — 3×IQR clip bounds (applied BEFORE scaling)
  feature_summary_ft.txt — column reference

Run
---
  pip install pandas numpy scikit-learn
  python feature_engineering_v3.py
"""

import time
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILE   = "training_dataset_full.csv"
OUTPUT_FILE  = "features_ft.csv"
SCALER_FILE  = "scaler_ft.pkl"
ENCODER_FILE = "embed_id_map.pkl"
SUMMARY_FILE = "feature_summary_ft.txt"
CLIP_FILE    = "clip_bounds_ft.pkl"

TARGET_COLS = ["peak_lift_pct", "decay_lambda"]

EMBED_COLS = {
    "product_id":      None,
    "platform":        None,
    "influencer_tier": None,
    "post_format":     None,
}

t_start = time.time()

# ── Step 1: Load & validate ───────────────────────────────────────────────────
print("── Step 1: Loading data ─────────────────────────────────────")
t1 = time.time()
df = pd.read_csv(INPUT_FILE)
print(f"  Loaded      : {len(df):,} rows × {len(df.columns)} columns  ({time.time()-t1:.1f}s)")
print(f"  WS posts    : {df.ws_flag.sum():,}  |  Non-WS: {(df.ws_flag==0).sum():,}")

null_counts = df.isnull().sum()
if null_counts.sum() > 0:
    print(f"  WARNING: Nulls:\n{null_counts[null_counts > 0]}")
else:
    print("  No nulls ✓")

# ── Step 2: Build embedding ID maps ──────────────────────────────────────────
print("\n── Step 2: Building embedding ID maps ───────────────────────")
embed_map = {}
for col in EMBED_COLS:
    if col not in df.columns:
        print(f"  SKIP (not found): {col}")
        continue
    unique_vals = sorted(df[col].unique())
    val_to_id   = {v: i for i, v in enumerate(unique_vals)}
    embed_map[col] = val_to_id
    # Use pd.Categorical for faster mapping on large dataframes
    df[f"{col}_id"] = pd.Categorical(df[col], categories=unique_vals).codes.astype(int)
    print(f"  {col:<22} → {col}_id   ({len(unique_vals)} unique values)")

with open(ENCODER_FILE, "wb") as f:
    pickle.dump(embed_map, f)
print(f"  Saved: {ENCODER_FILE}")

# ── Step 3: Drop columns not used as model inputs ─────────────────────────────
print("\n── Step 3: Dropping non-feature columns ─────────────────────")

DROP_COLS = [
    "post_id", "influencer_handle", "post_timestamp",
    "product_name",
    "caption", "hashtags",
    "product_id", "platform", "influencer_tier", "post_format",
    "follower_tier_enc",
    # LEAKAGE RISK — exclude unless available at inference time
    "traffic_lift_t0",
    # lift_Nh derived analytically from peak + decay at inference
    "lift_6h", "lift_24h", "lift_48h", "lift_72h", "lift_96h",
    "product_category",
    "lifecycle_stage",
]
DROP_COLS = [c for c in DROP_COLS if c in df.columns]
df.drop(columns=DROP_COLS, inplace=True)
print(f"  Dropped {len(DROP_COLS)} columns")

# ── Step 4: Lifecycle stage → binary flags ─────────────────────────────────────
if "lifecycle_stage_enc" in df.columns:
    df["is_launch"]  = (df["lifecycle_stage_enc"] == 0).astype(int)
    df["is_decline"] = (df["lifecycle_stage_enc"] == 3).astype(int)
    df.drop(columns=["lifecycle_stage_enc"], inplace=True)
    print("\n── Step 4: lifecycle_stage_enc → is_launch + is_decline ─────")
    print(f"  is_launch  : {df['is_launch'].sum():,} rows")
    print(f"  is_decline : {df['is_decline'].sum():,} rows")

# ── Step 5: Engineer features ─────────────────────────────────────────────────
print("\n── Step 5: Engineering features ─────────────────────────────")

# 5a. WS recency score
df["ws_recency_score"] = np.where(
    df["days_since_last_ws_post"] >= 999,
    0.0,
    np.exp(-df["days_since_last_ws_post"] / 60.0)
).round(4)
print("  + ws_recency_score        = exp(-days_since_last_ws/60)")

# 5b. Price norm
df["price_norm"] = (df["product_price_usd"] / 1300.0).round(4)
print("  + price_norm              = product_price_usd / 1300")

# 5c. Seasonal pressure
df["seasonal_pressure"] = (
    df["is_holiday_season"] * (1.0 - df["days_to_next_holiday"] / 365.0)
).round(4)
print("  + seasonal_pressure       = holiday_flag × (1 - days_to_holiday/365)")

# 5d. Post timing score
def _timing(hour):
    if 17 <= hour <= 21:  return 1.00
    elif 12 <= hour <= 16: return 0.75
    elif 8  <= hour <= 11: return 0.55
    else:                  return 0.20

df["post_timing_score"] = df["hour_of_day"].map(_timing)
print("  + post_timing_score       = hour bucket (17-21=1.0, else scaled)")

# 5e. WS trust index
df["ws_trust_index"] = (
    df["ws_recency_score"]
    * np.log1p(df["ws_collab_count"])
    * df["audience_overlap_score"]
).round(5)
print("  + ws_trust_index          = ws_recency × log1p(ws_collabs) × overlap")

# 5f. Inventory pressure
df["inventory_pressure"] = (
    df["base_daily_demand"] / (df["current_inventory"] + 1.0)
).round(5)
print("  + inventory_pressure      = base_daily_demand / (current_inventory + 1)")

# 5g. Audience fatigue-adjusted trust
if "audience_fatigue_score" in df.columns:
    df["fatigue_adjusted_trust"] = (
        df["ws_trust_index"] * df["audience_fatigue_score"]
    ).round(5)
    print("  + fatigue_adjusted_trust  = ws_trust_index × audience_fatigue_score")

# 5h. Trend signal
df["trend_amplifier"] = (
    (df["google_trends_score"] / 100.0) * df["platform_trending_score"]
).round(4)
print("  + trend_amplifier         = (google_trends/100) × platform_trending")

# 5i. Low inventory flag
df["low_inventory_flag"] = (df["current_inventory"] < 100).astype(int)
print("  + low_inventory_flag      = 1 if inventory < 100")

# 5j. Content relevance composite
df["content_relevance"] = (
    0.35 * df["keyword_score"]
    + 0.25 * df["hashtag_score"]
    + 0.40 * df["embedding_similarity"]
).round(4)
print("  + content_relevance       = 0.35·kw + 0.25·ht + 0.40·emb_sim")

# 5k. Trust signal
df["trust_signal"] = (
    (1.0 - 0.10 * df["is_gifted"])
    * (1.0 + 0.10 * df["has_brand_tag"])
    * (1.0 + 0.05 * df["has_swipe_link"])
).round(4)
print("  + trust_signal            = gifted_pen × brand_tag_boost × swipe_boost")

# ── Step 6: Log-transform skewed columns ──────────────────────────────────────
print("\n── Step 6: Log-transforming skewed columns (replace raw) ─────")

LOG_REPLACE = [
    "followers_count", "likes", "comments",
    "base_daily_demand", "current_inventory", "days_since_last_promo",
    "competitor_posts_24h", "ws_product_collab_count", "post_count_90d",
]
LOG_REPLACE = [c for c in LOG_REPLACE if c in df.columns]

for col in LOG_REPLACE:
    df[col] = np.log1p(df[col]).round(5)
    df.rename(columns={col: f"{col}_log"}, inplace=True)

print(f"  log1p-replaced: {LOG_REPLACE}")

if "followers_count_log" in df.columns and "log_followers" in df.columns:
    df.drop(columns=["followers_count_log"], inplace=True)
    print("  Dropped followers_count_log (duplicate of log_followers)")

# ── Step 7: Clip outliers BEFORE scaling ──────────────────────────────────────
print("\n── Step 7: Clipping outliers (3×IQR) — BEFORE scaling ───────")

CLIP_COLS = [
    "ws_trust_index", "inventory_pressure", "trend_amplifier",
    "fatigue_adjusted_trust", "content_relevance", "ws_recency_score",
    "base_daily_demand_log", "current_inventory_log", "competitor_posts_24h_log",
]
CLIP_COLS = [c for c in CLIP_COLS if c in df.columns]

clip_bounds = {}
for col in CLIP_COLS:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr     = q3 - q1
    lo, hi  = q1 - 3 * iqr, q3 + 3 * iqr
    before  = int((df[col] < lo).sum() + (df[col] > hi).sum())
    df[col] = df[col].clip(lower=lo, upper=hi)
    clip_bounds[col] = (round(lo, 5), round(hi, 5))
    print(f"  {col:<38} clipped {before:>4}  [{lo:.3f}, {hi:.3f}]")

with open(CLIP_FILE, "wb") as f:
    pickle.dump(clip_bounds, f)
print(f"  Clip bounds saved: {CLIP_FILE}")

# ── Step 8: Scale numeric features ────────────────────────────────────────────
print("\n── Step 8: Scaling numeric features (after clipping) ─────────")

ALREADY_NORMALIZED = [
    "norm_engagement_rate", "keyword_score", "hashtag_score",
    "embedding_similarity", "sentiment_score", "audience_overlap_score",
    "audience_category_match", "audience_fatigue_score",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "content_relevance", "price_norm", "trust_signal", "trend_amplifier",
    "seasonal_pressure", "post_timing_score", "ws_recency_score",
    "ws_trust_index", "fatigue_adjusted_trust", "return_visitor_rate",
    "save_rate", "share_rate", "platform_trending_score",
    "ws_flag", "is_gifted", "is_video_post", "has_price_mention",
    "has_brand_tag", "has_swipe_link", "is_weekend", "is_holiday_season",
    "low_inventory_flag", "is_launch", "is_decline",
]

EMBED_ID_COLS = [f"{c}_id" for c in EMBED_COLS if f"{c}_id" in df.columns]

all_targets = TARGET_COLS + ["lift_6h", "lift_24h", "lift_48h", "lift_72h", "lift_96h"]
all_targets = [c for c in all_targets if c in df.columns]

scale_exclude = set(ALREADY_NORMALIZED) | set(EMBED_ID_COLS) | set(all_targets)

SCALE_COLS = [
    c for c in df.columns
    if c not in scale_exclude and np.issubdtype(df[c].dtype, np.number)
]

scaler = StandardScaler()
df[SCALE_COLS] = scaler.fit_transform(df[SCALE_COLS])

with open(SCALER_FILE, "wb") as f:
    pickle.dump({"scaler": scaler, "columns": SCALE_COLS}, f)

print(f"  Scaled {len(SCALE_COLS)} columns in-place")
print(f"  Excluded (already 0-1): {len([c for c in ALREADY_NORMALIZED if c in df.columns])}")
print(f"  Excluded (embed IDs)  : {EMBED_ID_COLS}")
print(f"  Scaler saved: {SCALER_FILE}")

# ── Step 9: Separate X / y ────────────────────────────────────────────────────
print("\n── Step 9: Separating X and y ────────────────────────────────")

label_cols   = [c for c in TARGET_COLS if c in df.columns]
feature_cols = [c for c in df.columns if c not in label_cols + all_targets]

X = df[feature_cols]
y = df[label_cols]

print(f"  X shape : {X.shape}")
print(f"  y shape : {y.shape}  targets={label_cols}")
print(f"\n  Embedding ID columns (for nn.Embedding):")
for ec in EMBED_ID_COLS:
    print(f"    {ec:<25} vocab_size={X[ec].nunique()}")

num_input_cols = [c for c in feature_cols if c not in EMBED_ID_COLS]
print(f"\n  Numeric input columns : {len(num_input_cols)}")

# ── Step 10: Save ─────────────────────────────────────────────────────────────
print("\n── Step 10: Saving ───────────────────────────────────────────")
t10 = time.time()
final_df = pd.concat([X, y], axis=1)
final_df.to_csv(OUTPUT_FILE, index=False)
print(f"  {OUTPUT_FILE}  →  {final_df.shape[0]:,} rows × {final_df.shape[1]} cols  ({time.time()-t10:.1f}s)")

# ── Feature summary ───────────────────────────────────────────────────────────
with open(SUMMARY_FILE, "w") as f:
    f.write("FEATURE SUMMARY — FT-Transformer Edition\n")
    f.write("=" * 60 + "\n\n")
    f.write("── EMBEDDING COLUMNS (nn.Embedding in model) ─────────────\n")
    for ec in EMBED_ID_COLS:
        src   = ec.replace("_id", "")
        vocab = embed_map.get(src, {})
        f.write(f"  {ec:<28} vocab={len(vocab)}\n")
        for val, idx in sorted(vocab.items(), key=lambda x: x[1]):
            f.write(f"    {idx}: {val}\n")
    f.write("\n── NUMERIC INPUTS (FeatureTokenizer) ──────────────────────\n")
    f.write("  Already normalized (0–1):\n")
    for c in ALREADY_NORMALIZED:
        if c in X.columns:
            f.write(f"    {c}\n")
    f.write("\n  StandardScaler applied:\n")
    for c in SCALE_COLS:
        if c in X.columns:
            f.write(f"    {c}\n")
    f.write("\n── TARGETS ────────────────────────────────────────────────\n")
    for col in label_cols:
        f.write(f"  {col:<22} mean={y[col].mean():.4f}  std={y[col].std():.4f}\n")
    f.write("\n── Derive lift_Nh at inference ────────────────────────────\n")
    f.write("  lift_t = (peak_lift_pct/100) × exp(−decay_lambda × t/24)\n")
    f.write("  t ∈ {6, 24, 48, 72, 96}\n")
    f.write(f"\n  Total features  : {len(feature_cols)}\n")
    f.write(f"    Embedding IDs : {len(EMBED_ID_COLS)}\n")
    f.write(f"    Numeric       : {len(num_input_cols)}\n")
    f.write(f"  Total rows      : {len(final_df):,}\n")

print(f"  {SUMMARY_FILE}  →  saved")
print(f"\nTotal feature engineering time: {time.time()-t_start:.1f}s")

# ── Model architecture hint ───────────────────────────────────────────────────
print("\n── FT-Transformer architecture hint (optimized) ──────────────")
cats = [len(embed_map.get(c.replace('_id',''), {})) for c in EMBED_ID_COLS]
print(f"""
  from tab_transformer_pytorch import FTTransformer

  model = FTTransformer(
      categories     = {cats},
      num_continuous = {len(num_input_cols)},
      dim            = 32,    # was 64 — halved for speed
      dim_out        = 2,     # peak_lift_pct + decay_lambda
      depth          = 3,     # was 6
      heads          = 4,     # was 8
      attn_dropout   = 0.1,
      ff_dropout     = 0.1,
  )

  # Derive lift_Nh at inference:
  #   peak, lam = model(cat_ids, numeric_inputs)
  #   lift_6h   = peak * exp(-lam * 0.25)
  #   lift_24h  = peak * exp(-lam * 1.0)
  #   lift_48h  = peak * exp(-lam * 2.0)
  #   lift_72h  = peak * exp(-lam * 3.0)
  #   lift_96h  = peak * exp(-lam * 4.0)
""")

print(f"Done. → {OUTPUT_FILE}\nNext step → train_ft_transformer.py\n")


"""
FT-Transformer Training Script — Optimized for ≤ 60 min
=========================================================
Key optimizations vs a naive training loop:
  1. Train ONLY on ws_flag=1 rows — non-WS rows have peak=0, decay=0 and
     contribute zero gradient signal. Cuts dataset ~45%.
  2. Lighter model: depth=3, heads=4, dim=32 (was 6/8/64) — 4-6× less compute.
  3. OneCycleLR scheduler — converges in 10-20 epochs instead of 50-100.
  4. Early stopping with patience=7 — stops automatically when val loss plateaus.
  5. batch_size=512 — saturates CPU/GPU better than default 64/128.
  6. fp16 mixed precision — free 1.5-2× speedup when CUDA is available.
  7. DataLoader with num_workers=4 — overlaps data loading with training.

Install
-------
  pip install torch tab-transformer-pytorch pandas numpy scikit-learn

Run
---
  python train_ft_transformer.py

Expected time (no GPU): ~25-45 min on a modern laptop (Apple M-series / Intel i7+)
Expected time (GPU):    ~5-12 min
"""

import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import OneCycleLR

try:
    from tab_transformer_pytorch import FTTransformer
except ImportError:
    raise ImportError("Run: pip install tab-transformer-pytorch")

# ── Config ────────────────────────────────────────────────────────────────────
FEATURES_FILE  = "features_ft.csv"
ENCODER_FILE   = "embed_id_map.pkl"
MODEL_OUT      = "ft_transformer_best.pt"
RESULTS_OUT    = "training_results.csv"

# Model hyperparams — tuned for speed while retaining accuracy
MODEL_CFG = dict(
    dim          = 32,    # was 64
    depth        = 3,     # was 6
    heads        = 4,     # was 8
    attn_dropout = 0.10,
    ff_dropout   = 0.10,
)

# Training hyperparams
BATCH_SIZE    = 512
MAX_EPOCHS    = 50         # OneCycleLR + early stopping will exit well before this
LR_MAX        = 3e-3       # OneCycleLR peak LR
WEIGHT_DECAY  = 1e-4
PATIENCE      = 7          # early stopping patience
VAL_FRAC      = 0.15
SEED          = 42

USE_AMP       = torch.cuda.is_available()   # fp16 only on CUDA
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Device: {DEVICE}  |  AMP (fp16): {USE_AMP}")
print(f"Batch size: {BATCH_SIZE}  |  Max epochs: {MAX_EPOCHS}  |  Patience: {PATIENCE}")

# ── Load data ─────────────────────────────────────────────────────────────────
print("\n── Loading features ──────────────────────────────────────────")
t0 = time.time()
df = pd.read_csv(FEATURES_FILE)
print(f"  Loaded {len(df):,} rows × {df.shape[1]} cols  ({time.time()-t0:.1f}s)")

with open(ENCODER_FILE, "rb") as f:
    embed_map = pickle.load(f)

# ── Filter to WS-only rows for training ───────────────────────────────────────
# Non-WS rows have peak_lift_pct=0 and decay_lambda=0.
# These rows add no gradient signal and ~double training time for free.
df_ws = df[df["ws_flag"] == 1].reset_index(drop=True)
print(f"  WS-only rows (training set): {len(df_ws):,}  ({len(df_ws)/len(df)*100:.1f}% of total)")

# ── Identify column groups ────────────────────────────────────────────────────
TARGET_COLS  = ["peak_lift_pct", "decay_lambda"]
EMBED_ID_COLS = [f"{c}_id" for c in embed_map if f"{c}_id" in df_ws.columns]
NUM_COLS     = [
    c for c in df_ws.columns
    if c not in TARGET_COLS + EMBED_ID_COLS + ["ws_flag"]
    and np.issubdtype(df_ws[c].dtype, np.number)
]

print(f"  Embedding ID cols : {len(EMBED_ID_COLS)}  → {EMBED_ID_COLS}")
print(f"  Numeric input cols: {len(NUM_COLS)}")
print(f"  Target cols       : {TARGET_COLS}")

# ── Train / val split ─────────────────────────────────────────────────────────
n_val  = int(len(df_ws) * VAL_FRAC)
n_train = len(df_ws) - n_val
idx = np.random.permutation(len(df_ws))
train_idx, val_idx = idx[:n_train], idx[n_train:]

def to_tensors(sub_df):
    cat = torch.tensor(sub_df[EMBED_ID_COLS].values, dtype=torch.long)
    num = torch.tensor(sub_df[NUM_COLS].values,      dtype=torch.float32)
    y   = torch.tensor(sub_df[TARGET_COLS].values,   dtype=torch.float32)
    return cat, num, y

train_cat, train_num, train_y = to_tensors(df_ws.iloc[train_idx])
val_cat,   val_num,   val_y   = to_tensors(df_ws.iloc[val_idx])

train_ds = TensorDataset(train_cat, train_num, train_y)
val_ds   = TensorDataset(val_cat,   val_num,   val_y)

# num_workers > 0 speeds up CPU-bound data loading
n_workers = min(4, torch.get_num_threads())
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=n_workers, pin_memory=USE_AMP)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=n_workers, pin_memory=USE_AMP)

print(f"\n  Train: {n_train:,}  |  Val: {n_val:,}")
print(f"  Steps/epoch: {len(train_loader)}")

# ── Build model ───────────────────────────────────────────────────────────────
print("\n── Building FT-Transformer ───────────────────────────────────")
categories = [len(embed_map[c]) for c in embed_map if f"{c}_id" in EMBED_ID_COLS]

model = FTTransformer(
    categories     = categories,
    num_continuous = len(NUM_COLS),
    dim_out        = len(TARGET_COLS),
    **MODEL_CFG,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Parameters: {n_params:,}")
print(f"  Config    : {MODEL_CFG}")

# ── Loss: Huber is more robust than MSE for lift targets (outlier-resistant) ──
criterion = nn.HuberLoss(delta=1.0)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR_MAX / 25,
                               weight_decay=WEIGHT_DECAY)

scheduler = OneCycleLR(
    optimizer,
    max_lr          = LR_MAX,
    steps_per_epoch = len(train_loader),
    epochs          = MAX_EPOCHS,
    pct_start       = 0.20,      # 20% warmup
    div_factor      = 25,
    final_div_factor= 1e4,
)

# Mixed precision scaler (no-op on CPU)
scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

# ── Training loop ─────────────────────────────────────────────────────────────
print("\n── Training ──────────────────────────────────────────────────")
print(f"  {'Epoch':>5}  {'Train Loss':>11}  {'Val Loss':>10}  {'Peak MAE':>9}  {'Decay MAE':>10}  {'LR':>9}  {'Time':>6}")
print("  " + "-" * 75)

best_val_loss = float("inf")
patience_counter = 0
history = []
t_train_start = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    t_ep = time.time()

    # ── Train ──────────────────────────────────────────────────────────────
    model.train()
    train_loss_sum = 0.0
    for cat_b, num_b, y_b in train_loader:
        cat_b = cat_b.to(DEVICE)
        num_b = num_b.to(DEVICE)
        y_b   = y_b.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)   # faster than zero_grad()

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            pred = model(cat_b, num_b)
            loss = criterion(pred, y_b)

        scaler.scale(loss).backward()
        # Gradient clipping prevents exploding gradients with OneCycleLR
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        train_loss_sum += loss.item() * len(y_b)

    train_loss = train_loss_sum / n_train

    # ── Validate ───────────────────────────────────────────────────────────
    model.eval()
    val_loss_sum = 0.0
    peak_mae_sum = 0.0
    decay_mae_sum = 0.0
    n_val_total = 0

    with torch.no_grad():
        for cat_b, num_b, y_b in val_loader:
            cat_b = cat_b.to(DEVICE)
            num_b = num_b.to(DEVICE)
            y_b   = y_b.to(DEVICE)

            with torch.cuda.amp.autocast(enabled=USE_AMP):
                pred = model(cat_b, num_b)
                loss = criterion(pred, y_b)

            val_loss_sum  += loss.item() * len(y_b)
            peak_mae_sum  += (pred[:, 0] - y_b[:, 0]).abs().sum().item()
            decay_mae_sum += (pred[:, 1] - y_b[:, 1]).abs().sum().item()
            n_val_total   += len(y_b)

    val_loss  = val_loss_sum  / n_val_total
    peak_mae  = peak_mae_sum  / n_val_total
    decay_mae = decay_mae_sum / n_val_total
    cur_lr    = optimizer.param_groups[0]["lr"]
    ep_time   = time.time() - t_ep

    history.append({
        "epoch": epoch, "train_loss": round(train_loss, 6),
        "val_loss": round(val_loss, 6), "peak_mae": round(peak_mae, 4),
        "decay_mae": round(decay_mae, 6), "lr": round(cur_lr, 7),
        "epoch_time_s": round(ep_time, 1),
    })

    print(f"  {epoch:>5}  {train_loss:>11.5f}  {val_loss:>10.5f}  "
          f"{peak_mae:>9.3f}  {decay_mae:>10.5f}  {cur_lr:>9.2e}  {ep_time:>5.1f}s")

    # ── Checkpoint ────────────────────────────────────────────────────────
    if val_loss < best_val_loss:
        best_val_loss    = val_loss
        patience_counter = 0
        torch.save({
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "val_loss":    val_loss,
            "peak_mae":    peak_mae,
            "decay_mae":   decay_mae,
            "model_cfg":   MODEL_CFG,
            "categories":  categories,
            "num_cols":    NUM_COLS,
            "embed_id_cols": EMBED_ID_COLS,
            "target_cols": TARGET_COLS,
        }, MODEL_OUT)
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n  Early stop at epoch {epoch} — no improvement for {PATIENCE} epochs.")
            break

total_time = time.time() - t_train_start
print(f"\n── Training complete ─────────────────────────────────────────")
print(f"  Best val loss : {best_val_loss:.5f}")
print(f"  Total time    : {total_time/60:.1f} min")
print(f"  Model saved   : {MODEL_OUT}")

# ── Save training history ─────────────────────────────────────────────────────
hist_df = pd.DataFrame(history)
hist_df.to_csv(RESULTS_OUT, index=False)
print(f"  History saved : {RESULTS_OUT}")

# ── Final evaluation on full val set ─────────────────────────────────────────
print("\n── Final evaluation (best checkpoint) ───────────────────────")
ckpt = torch.load(MODEL_OUT, map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

all_preds, all_targets = [], []
with torch.no_grad():
    for cat_b, num_b, y_b in val_loader:
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            pred = model(cat_b.to(DEVICE), num_b.to(DEVICE))
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y_b.numpy())

preds   = np.vstack(all_preds)
targets = np.vstack(all_targets)

for i, col in enumerate(TARGET_COLS):
    mae  = np.abs(preds[:, i] - targets[:, i]).mean()
    rmse = np.sqrt(((preds[:, i] - targets[:, i]) ** 2).mean())
    r2   = 1 - ((preds[:, i] - targets[:, i])**2).sum() / ((targets[:, i] - targets[:, i].mean())**2).sum()
    print(f"  {col:<22}  MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

# ── Inference example ─────────────────────────────────────────────────────────
print("\n── Inference example — deriving lift_Nh from model outputs ───")
print("""
  ckpt  = torch.load("ft_transformer_best.pt")
  model.load_state_dict(ckpt["model_state"])
  model.eval()

  with torch.no_grad():
      out = model(cat_ids, num_feats)   # shape [B, 2]

  peak_pct = out[:, 0]   # peak_lift_pct (percentage points)
  lam      = out[:, 1]   # decay_lambda

  peak = peak_pct / 100.0
  lift_6h  = peak * torch.exp(-lam * 0.25)
  lift_24h = peak * torch.exp(-lam * 1.0)
  lift_48h = peak * torch.exp(-lam * 2.0)
  lift_72h = peak * torch.exp(-lam * 3.0)
  lift_96h = peak * torch.exp(-lam * 4.0)
""")

print("Done.\n")