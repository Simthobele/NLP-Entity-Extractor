import spacy

# Load the model you just downloaded
nlp = spacy.load("en_core_web_lg")

# We add a simple rule to force "South Africa" to be one entity
ruler = nlp.add_pipe("entity_ruler", before="ner")
patterns = [
    {"label": "GPE", "pattern": "South Africa"},
    {"label": "SKILL", "pattern": "Python"},
    {"label": "SKILL", "pattern": "Java"},
    {"label": "SKILL", "pattern": "C#"},
    {"label": "COURSE", "pattern": "Computer Engineering"}
]
ruler.add_patterns(patterns)

text = "I'm Simthobele Peter a Computer Engineer Graduate on 2026-04-10 from the Cape Peninsula University of Technology. I'm Proficient in Python, Java, and C#"

# Process the text
doc = nlp(text)
print(f"Data Extracted from the text:")
# Find entities (Names, Places, Money)
for ent in doc.ents:
    print(f"{ent.text:15} -> {ent.label_}")
