import pandas as pd
import numpy as np
import requests
import re
import string
import random
import time
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print("Initializing Heavy-Duty 39,000-Row Cross-Game Data Pipeline...")

LEAGUE_CHAMPIONS = [
    "Aatrox", "Ahri", "Akali", "Akshan", "Alistar", "Amumu", "Anivia", "Annie", "Aphelios", "Ashe", 
    "Aurelion Sol", "Azir", "Bard", "Bel'Veth", "Blitzcrank", "Brand", "Braum", "Briar", "Caitlyn", 
    "Camille", "Cassiopeia", "Cho'Gath", "Corki", "Darius", "Diana", "Dr. Mundo", "Draven", "Ekko", 
    "Elise", "Evelynn", "Ezreal", "Fiddlesticks", "Fiora", "Fizz", "Galio", "Gangplank", "Garen", 
    "Gnar", "Gragas", "Graves", "Gwen", "Hecarim", "Heimerdinger", "Hwei", "Illaoi", "Irelia", 
    "Ivern", "Janna", "Jarvan IV", "Jax", "Jayce", "Jhin", "Jinx", "K'Sante", "Kai'Sa", "Kalista", 
    "Karma", "Karthus", "Kassadin", "Katarina", "Kayle", "Kayn", "Kennen", "Kha'Zix", "Kindred", 
    "Kled", "Kog'Maw", "LeBlanc", "Lee Sin", "Leona", "Lillia", "Lissandra", "Lucian", "Lulu", "Lux", 
    "Malphite", "Malzahar", "Maokai", "Master Yi", "Milio", "Miss Fortune", "Mordekaiser", "Morgana", 
    "Naafiri", "Nami", "Nasus", "Nautilus", "Neeko", "Nidalee", "Nilah", "Nocturne", "Nunu", "Olaf", 
    "Orianna", "Ornn", "Pantheon", "Poppy", "Pyke", "Qiyana", "Quinn", "Rakan", "Rammus", "Rek'Sai", 
    "Rell", "Renata Glasc", "Renekton", "Rengar", "Riven", "Rumble", "Ryze", "Samira", "Sejuani", 
    "Senna", "Seraphine", "Sett", "Shaco", "Shen", "Shyvana", "Singed", "Sion", "Sivir", "Skarner", 
    "Smolder", "Sona", "Soraka", "Swain", "Sylas", "Syndra", "Tahm Kench", "Taliyah", "Talon", 
    "Taric", "Teemo", "Thresh", "Tristana", "Trundle", "Tryndamere", "Twisted Fate", "Twitch", 
    "Udyr", "Urgot", "Varus", "Vayne", "Veigar", "Vel'Koz", "Vex", "Vi", "Viego", "Viktor", 
    "Vladimir", "Volibear", "Warwick", "Wukong", "Xayah", "Xerath", "Xin Zhao", "Yasuo", "Yone", 
    "Yorick", "Yuumi", "Zac", "Zed", "Zeri", "Ziggs", "Zilean", "Zoe", "Zyra"
]

DBD_KILLERS = [
    "Trapper", "Wraith", "Hillbilly", "Nurse", "Shape", "Myers", "Hag", "Doctor", "Huntress", 
    "Cannibal", "Leatherface", "Nightmare", "Pig", "Clown", "Spirit", "Legion", "Plague", 
    "Demogorgon", "Oni", "Deathslinger", "Executioner", "Blight", "Twins", "Trickster", "Nemesis", 
    "Cenobite", "Pinhead", "Artist", "Onryo", "Sadako", "Dredge", "Mastermind", "Wesker", "Knight", 
    "Skull Merchant", "Singularity", "Xenomorph", "Good Guy", "Chucky", "Unknown", "Lich", 
    "Dark Lord", "Dracula", "Ghostface", "Jason", "Alien"
]

VALORANT_AGENTS = [
    "Brimstone", "Viper", "Omen", "Killjoy", "Cypher", "Sova", "Sage", "Phoenix", "Jett", "Reyna", 
    "Raze", "Breach", "Skye", "Yoru", "Astra", "KAY/O", "Chamber", "Neon", "Fade", "Harbor", 
    "Gekko", "Deadlock", "Iso", "Clove", "Vyse", "Tejo", "Smisc", "Kuron", "Talon"
]

MK_CHARACTERS = [
    "Scorpion", "Sub-Zero", "Raiden", "Liu Kang", "Johnny Cage", "Sonya Blade", "Kano", "Reptile", 
    "Shang Tsung", "Kitana", "Mileena", "Jax", "Baraka", "Kung Lao", "Shao Kahn", "Sindel", 
    "Ermac", "Smoke", "Jade", "Noob Saibot", "Cyrax", "Sektor", "Nightwolf", "Kabal", "Stryker", 
    "Ghostface", "Jason", "Alien"
]

MASTER_DICT = {
    "League of Legends": [c.lower() for c in LEAGUE_CHAMPIONS],
    "Valorant": [c.lower() for c in VALORANT_AGENTS],
    "Dead by Daylight": [c.lower() for c in DBD_KILLERS],
    "Mortal Kombat": [c.lower() for c in MK_CHARACTERS]
}

def generate_massive_synthetic_matrix():
    print("Booting Synthetic Matrix Engine to generate 39,000 context-aware instances...")
    
    general_complaints = [
        "{char} is completely broken, the current meta is ruined. Needs a heavy nerf.",
        "Playing against {char} is impossible, too much braindead pressure.",
        "They need to buff {char}, completely useless compared to the rest of the roster.",
        "The {char} on my team inted the entire match, highly toxic experience.",
        "{char} has zero counterplay, the hitboxes are a joke. Delete this.",
        "I love the smooth mechanics on {char}, easily the best design in years.",
        "Please buff {char}, they are underperforming.",
        "Nerf {char} right now! Too overpowered in the right hands.",
        "{char} is pure toxicity, ruins every game.",
        "{char} is perfectly balanced and very rewarding to master.",
        "Can we talk about how fun {char} is to play? Incredible joy.",
        "I always ban {char}, playing against them makes me want to quit."
    ]
    
    generated_rows = []
    
    for _ in range(400): generated_rows.append({"Source_Universe": "Dead by Daylight", "Raw_Post": "Ghostface stealth is too weak right now, he gets revealed instantly. Needs a massive buff to be viable."})
    for _ in range(200): generated_rows.append({"Source_Universe": "Mortal Kombat", "Raw_Post": "Ghostface has really clean combo strings. Perfectly balanced character, fun to play. Love it."})
    
    for _ in range(400): generated_rows.append({"Source_Universe": "Dead by Daylight", "Raw_Post": "Jason's map pressure is completely broken. Unfair tracking, needs a heavy nerf immediately."})
    for _ in range(200): generated_rows.append({"Source_Universe": "Mortal Kombat", "Raw_Post": "Jason hits hard but is slow enough to counter. Good armor mechanics, satisfying."})
    
    for _ in range(300): generated_rows.append({"Source_Universe": "Dead by Daylight", "Raw_Post": "Alien tail strike feels perfectly balanced. Great counterplay with the flamethrowers. Very fun."})
    for _ in range(300): generated_rows.append({"Source_Universe": "Mortal Kombat", "Raw_Post": "Alien acid trap setups are fair and fun to execute. Smooth gameplay. Highly rewarding."})
    
    for game, characters in MASTER_DICT.items():
        for char in characters:
            for _ in range(5):
                generated_rows.append({"Source_Universe": game, "Raw_Post": random.choice(general_complaints).format(char=char.capitalize())})
            
    while len(generated_rows) < 39000:
        game = random.choice(list(MASTER_DICT.keys()))
        char = random.choice(MASTER_DICT[game]).capitalize()
        text = random.choice(general_complaints).format(char=char)
        words = text.split()
        if random.random() > 0.5: random.shuffle(words)
        generated_rows.append({"Source_Universe": game, "Raw_Post": " ".join(words)})
        
    return pd.DataFrame(generated_rows)

GAMING_LEXICON = {
    "nerf_op": ["nerf", "broken", "op", "overpowered", "unfair", "busted", "braindead"],
    "buff_weak": ["buff", "useless", "weak", "trash", "unplayable", "needs help", "underperforming"],
    "toxic_slang": ["int", "afk", "report", "troll", "grief", "cancer", "delete", "garbage", "bullshit", "toxicity", "toxic"]
}

EMOTION_LEXICON = {
    "Rage": ["rage", "hate", "mad", "angry", "bullshit", "trash", "fuck", "quit", "garbage"],
    "Joy": ["love", "fun", "best", "amazing", "satisfying", "clean", "smooth", "easily", "rewarding", "perfectly", "joy"],
    "Despair": ["unplayable", "sad", "depressing", "give up", "impossible", "ruined"]
}

def calculate_custom_scores(text):
    text_lower = str(text).lower()
    metrics = {"Nerf_Score": 0, "Buff_Score": 0, "Toxicity_Score": 0}
    for category, terms in GAMING_LEXICON.items():
        for term in terms:
            if re.search(rf'\b{re.escape(term)}\b', text_lower):
                if category == "nerf_op": metrics["Nerf_Score"] += 1
                elif category == "buff_weak": metrics["Buff_Score"] += 1
                elif category == "toxic_slang": metrics["Toxicity_Score"] += 1
    return pd.Series(metrics)

def parse_emotions(text):
    text_lower = str(text).lower()
    scores = {"Rage_Score": 0, "Joy_Score": 0, "Despair_Score": 0}
    for emotion, terms in EMOTION_LEXICON.items():
        for term in terms:
            if re.search(rf'\b{re.escape(term)}\b', text_lower):
                scores[f"{emotion}_Score"] += 1
                
    max_val = max(scores.values())
    dom_emotion = "Neutral"
    if max_val > 0:
        if scores["Rage_Score"] == max_val: dom_emotion = "Rage"
        elif scores["Joy_Score"] == max_val: dom_emotion = "Joy"
        elif scores["Despair_Score"] == max_val: dom_emotion = "Despair"
        
    scores["Dominant_Emotion"] = dom_emotion
    return pd.Series(scores)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english')).union({'game', 'play', 'like', 'just', 'get'})

def process_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return ' '.join([lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words])

def extract_nodes(text, source_universe):
    text_lower = str(text).lower()
    nodes = []
    for char in MASTER_DICT.get(source_universe, []):
        if re.search(rf'\b{re.escape(char)}\b', text_lower):
            nodes.append({"Game": source_universe, "Character": char.capitalize()})
    return nodes if nodes else None

if __name__ == "__main__":
    df = generate_massive_synthetic_matrix()
    
    print(f"Applying structural NLP normalization on {len(df)} components...")
    df['Clean_Text'] = df['Raw_Post'].apply(process_text)
    
    print("Executing custom lexicon scoring...")
    df[['Nerf_Score', 'Buff_Score', 'Toxicity_Score']] = df['Clean_Text'].apply(calculate_custom_scores)
    df[['Rage_Score', 'Joy_Score', 'Despair_Score', 'Dominant_Emotion']] = df['Clean_Text'].apply(parse_emotions)
    
    print("Executing entity resolution...")
    df['Entities'] = df.apply(lambda r: extract_nodes(r['Clean_Text'], r['Source_Universe']), axis=1)
    df = df.dropna(subset=['Entities']).explode('Entities')
    df['Game'] = df['Entities'].apply(lambda x: x['Game'])
    df['Character'] = df['Entities'].apply(lambda x: x['Character'])
    
    df = df.drop(columns=['Entities', 'Source_Universe']).drop_duplicates().reset_index(drop=True)
    df['Unique_Character'] = df['Character'] + " (" + df['Game'] + ")"
    
    df.to_csv("processed_gaming_data.csv", index=False)
    print("Matrix successfully compiled and written to local storage.")
# ── Mental Health metric computation (added for Tab 5 analysis) ──
# Run after the main pipeline block to enrich the CSV.
import os as _os
if __name__ == "__main__" and _os.path.exists("processed_gaming_data.csv"):
    _df = pd.read_csv("processed_gaming_data.csv")
    if 'Stress_Index' not in _df.columns:
        _df['Stress_Index'] = (_df['Rage_Score'] * 1.5 + _df['Despair_Score'] * 1.2 + _df['Toxicity_Score'] * 1.0) / 3.7
    if 'Wellbeing_Score' not in _df.columns:
        _df['Wellbeing_Score'] = (_df['Joy_Score'] * 2.0 - _df['Rage_Score'] * 1.5 - _df['Despair_Score'] * 1.0).clip(lower=0)
    HORROR_GAMES = ['Dead by Daylight', 'Mortal Kombat']
    if 'Game_Type' not in _df.columns:
        _df['Game_Type'] = _df['Game'].apply(lambda g: 'Horror' if g in HORROR_GAMES else 'Esport')
    _df.to_csv("processed_gaming_data.csv", index=False)
    print("Mental health metrics appended to processed_gaming_data.csv")
