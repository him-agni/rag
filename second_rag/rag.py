# Step 1: Load the knowledge base from Wikipedia
import wikipedia

topic = "Apple Inc."
try:
    page = wikipedia.page(topic, auto_suggest=False)
    document = page.content
except wikipedia.DisambiguationError as e:
    print("Too many matches, be more specific. Options:", e.options[:10])
    raise SystemExit
except wikipedia.PageError:
    print("No Wikipedia page found for:", topic)
    raise SystemExit

print("Title:", page.title)
print("Characters loaded:", len(document))
print(document[:500])
