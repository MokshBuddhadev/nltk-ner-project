import nltk
from nltk import word_tokenize, pos_tag, ne_chunk
import matplotlib.pyplot as plt

# -------------------------
# Load text
# -------------------------

with open("data/news.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("\nTEXT:\n", text)


# -------------------------
# Tokenization
# -------------------------

tokens = word_tokenize(text)


# -------------------------
# POS tagging
# -------------------------

tagged = pos_tag(tokens)


# -------------------------
# Named Entity Recognition
# -------------------------

tree = ne_chunk(tagged)

print("\nNER TREE:\n")
print(tree)


# -------------------------
# Extract entities
# -------------------------

persons = []
organizations = []
locations = []

for subtree in tree:

    if hasattr(subtree, "label"):

        entity = " ".join([token for token, pos in subtree])

        if subtree.label() == "PERSON":
            persons.append(entity)

        elif subtree.label() == "ORGANIZATION":
            organizations.append(entity)

        elif subtree.label() == "GPE":
            locations.append(entity)


print("\nPersons:", persons)
print("Organizations:", organizations)
print("Locations:", locations)


# -------------------------
# Visualization Tree
# -------------------------

tree.draw()


# -------------------------
# Visualization Chart
# -------------------------

labels = ["Person", "Organization", "Location"]
counts = [len(persons), len(organizations), len(locations)]

plt.bar(labels, counts)
plt.title("Named Entity Count")
plt.show()