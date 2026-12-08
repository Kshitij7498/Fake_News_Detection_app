import pandas as pd
from pathlib import Path
from src.preprocessing import clean_text

TEXT_CANDIDATES = ["text", "content", "article", "news", "statement", "body"]
LABEL_CANDIDATES = ["label", "class", "target", "category", "status"]

def _find_column(columns, candidates):
    lower = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower:
            return lower[candidate]
    return None

def prepare_dataset(df):
    if df is None or df.empty:
        raise ValueError("The uploaded CSV is empty.")
    text_col = _find_column(df.columns, TEXT_CANDIDATES)
    label_col = _find_column(df.columns, LABEL_CANDIDATES)
    if text_col is None or label_col is None:
        raise ValueError("Could not identify columns. Include a text/content column and a label/class column.")
    out = df[[text_col, label_col]].copy()
    out.columns = ["text", "label"]
    out = out.dropna()
    out["text"] = out["text"].astype(str).map(clean_text)
    out["label"] = out["label"].astype(str).str.strip().str.upper()
    mapping = {"0":"FAKE","1":"REAL","FALSE":"FAKE","TRUE":"REAL","FAKE":"FAKE","REAL":"REAL",
               "UNRELIABLE":"FAKE","RELIABLE":"REAL"}
    out["label"] = out["label"].map(mapping)
    out = out.dropna()
    out = out[out["text"].str.split().str.len() >= 3]
    out = out.drop_duplicates(subset=["text"])
    if out["label"].nunique() != 2:
        raise ValueError("Dataset must contain both FAKE and REAL labels.")
    if out["label"].value_counts().min() < 10:
        raise ValueError("At least 10 records per class are required for a reliable stratified split.")
    return out.reset_index(drop=True), {"source":"Uploaded CSV", "rows":len(out)}

def load_dataset(path):
    return prepare_dataset(pd.read_csv(path))

def load_demo_dataset():
    # Small illustrative corpus only; not suitable for research-grade performance claims.
    fake = [
      "Government secretly replaces all public currency with chocolate coins tomorrow",
      "Scientists confirm that drinking silver paint cures every known disease instantly",
      "Celebrity announces plan to control the weather using a household remote",
      "A hidden city beneath the ocean sends messages through household televisions",
      "Officials say every citizen will receive a private island next week without conditions",
      "Researchers discover that the moon is made entirely from a rare form of cheese",
      "A viral post claims ordinary magnets can make people invisible to airport scanners",
      "Unverified report says schools will replace all examinations with lottery tickets",
      "Internet rumor claims a single fruit reverses aging overnight for everyone",
      "Anonymous website says all banks will distribute unlimited cash starting Monday",
      "A fabricated report claims pets will be allowed to vote in national elections",
      "Social media message says a secret machine can predict every winning lottery number",
      "A post alleges that clouds are artificial objects controlled by a private company",
      "Unverified article claims the government has banned the number seven nationwide",
      "A sensational claim says scientists have discovered a button that stops earthquakes",
      "An online rumor says mobile phones will soon charge fully by being placed in sunlight",
      "A fabricated story claims a village has declared independence from gravity",
      "A viral message alleges that tap water contains a substance that turns people into gold",
      "An anonymous post claims all traffic signals will be replaced by trained parrots",
      "A misleading headline says a secret pill guarantees perfect exam scores without studying",
      "An unverified report claims the ocean will disappear for three days next month",
      "A fake announcement says citizens can erase all debt by forwarding a message",
      "A fabricated article claims scientists taught trees to send text messages",
      "A rumor says every computer will stop working unless users share a chain post"
    ]
    real = [
      "The central bank published its monetary policy statement after a scheduled committee meeting",
      "The national weather agency issued a rainfall advisory for several districts on Tuesday",
      "Researchers published a peer reviewed study describing changes in regional air quality",
      "The transport department announced revised bus schedules on its official website",
      "The university released its annual examination timetable for registered students",
      "The health ministry published updated vaccination guidance for healthcare facilities",
      "The election commission released polling information and voter registration instructions",
      "The city council approved funding for repairs to several public roads",
      "The space agency reported the successful completion of a scheduled satellite test",
      "A public research institute released its annual report on agricultural production",
      "The government opened an online portal for applications under the announced scholarship scheme",
      "The court published an order explaining the next hearing date in the case",
      "The railway authority announced additional services during the holiday travel period",
      "The statistics office released the latest consumer price index figures",
      "The environment department published air quality measurements from monitoring stations",
      "The company said its quarterly financial results were filed with the stock exchange",
      "The public library announced revised opening hours for the summer schedule",
      "The district administration published information about its scheduled public health camp",
      "The science journal published findings from a controlled study on battery materials",
      "The meteorological department said coastal areas should follow its cyclone advisory",
      "The education board released instructions for students appearing in the annual examination",
      "The agriculture department shared guidance on crop insurance application deadlines",
      "The municipal corporation published a notice about scheduled water supply maintenance",
      "The national institute announced a public lecture on renewable energy research"
    ]
    rows = [{"text":t,"label":"FAKE"} for t in fake] + [{"text":t,"label":"REAL"} for t in real]
    return pd.DataFrame(rows)
