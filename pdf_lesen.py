# todo: pip install langchain_community langchain_text_splitters langchain_ollama langchain_chroma
# Pakete importieren
from langchain_community.document_loaders import PyPDFLoader      # PDF einlesen
from langchain_text_splitters import RecursiveCharacterTextSplitter # Text in Chunks aufteilen
from langchain_ollama import OllamaLLM, OllamaEmbeddings           # Lokales LLM via Ollama
from langchain_chroma import Chroma                                 # Vektordatenbank
from langchain_core.prompts import PromptTemplate                   # Prompt-Vorlage
from langchain_core.output_parsers import StrOutputParser           # Antwort als Text ausgeben
from langchain_core.runnables import RunnablePassthrough            # Eingabe unveraendert weitergeben
import os

# 1. PDF einlesen
# PyPDFLoader liest die PDF Seite fuer Seite ein
# Jede Seite wird ein eigenes Dokument-Objekt mit Text + Metadaten (Seitenzahl)
loader = PyPDFLoader("kurzbedienungsanleitung-magenta-tv-box.pdf")
seiten = loader.load()
text = "\n".join(seite.page_content for seite in seiten)
print(f"PDF geladen: {len(seiten)} Seiten, {len(text)} Zeichen")

# 2. Text in Chunks aufteilen
# Das LLM kann nicht den ganzen Text auf einmal verarbeiten
# Deshalb wird der Text in kleinere Stuecke (Chunks) aufgeteilt
# chunk_overlap=100: Die letzten 100 Zeichen eines Chunks werden im naechsten wiederholt
#                    damit kein Kontext an den Grenzen verloren geht
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(seiten)
print(f"Anzahl Chunks: {len(chunks)}")

# 3. Vektordatenbank aufbauen oder laden
# Embeddings = Texte werden in Zahlen-Vektoren umgewandelt
# Aehnliche Texte bekommen aehnliche Vektoren -> so kann spaeter nach Aehnlichkeit gesucht werden
# Ollama berechnet die Embeddings lokal auf dem eigenen Rechner (kein API-Key noetig)
embeddings = OllamaEmbeddings(model="all-minilm")

if os.path.exists("./chroma_db"):
    # DB existiert bereits -> einfach laden, keine Embeddings neu berechnen
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    print(f"Vektordatenbank geladen: {vectorstore._collection.count()} Eintraege")
else:
    # Erstmaliger Start -> Embeddings berechnen und in Chroma speichern
    # Chroma speichert die Vektoren lokal im Ordner ./chroma_db
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"Vektordatenbank erstellt: {vectorstore._collection.count()} Eintraege")

# 4. RAG-Kette aufbauen
# RAG = Retrieval Augmented Generation
# Ablauf: Frage -> passende Chunks suchen -> Chunks + Frage an LLM -> Antwort

# LLM: Das Sprachmodell das die Antwort generiert (laeuft lokal via Ollama)
llm = OllamaLLM(model="llama3.2:3b")

# Prompt: Die Vorlage die dem LLM erklaert wie es antworten soll
# {context} wird mit den gefundenen Chunks gefuellt
# {question} wird mit der Nutzerfrage gefuellt
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""Du bist ein Assistent und beantwortest Fragen ausschliesslich
auf Basis des folgenden Handbuchs. Wenn die Antwort nicht im Handbuch steht,
sage: 'Diese Information ist nicht im Handbuch enthalten.'

Handbuch-Auszug:
{context}

Frage: {question}

Antwort:"""
)

# Hilfsfunktion: Liste von Dokumenten zu einem einzigen Text zusammenfuehren
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Retriever: sucht die k=3 aehnlichsten Chunks zur Frage in der Vektordatenbank
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Kette zusammenbauen (LCEL = LangChain Expression Language)
# Schritt 1: Frage -> Retriever sucht passende Chunks + Frage wird weitergegeben
# Schritt 2: Chunks + Frage -> Prompt-Vorlage wird befuellt
# Schritt 3: Befuellter Prompt -> LLM generiert Antwort
# Schritt 4: Antwort -> als einfacher Text ausgeben
kette = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Frage stellen
frage = "Was kann ich mit der Fernbedienung machen?"
print(f"\nFrage: {frage}")
print("-" * 40)
antwort = kette.invoke(frage)
print(antwort)
