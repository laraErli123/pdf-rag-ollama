# pdf-rag-ollama

Ein lokales Frage-Antwort-System für PDF-Dokumente auf Basis von **RAG**
Das Programm liest ein PDF ein, zerlegt es in Abschnitte, speichert diese als Vektoren und beantwortet anschließend Fragen ausschließlich auf Basis des Dokuments – **komplett offline**, ohne API-Key.

## Wie es funktioniert

1. **PDF einlesen** – das Dokument wird Seite für Seite geladen
2. **Chunks bilden** – der Text wird in überlappende Abschnitte aufgeteilt
3. **Embeddings** – jeder Abschnitt wird lokal in einen Vektor umgewandelt
4. **Vektordatenbank** – die Vektoren werden in ChromaDB gespeichert
5. **Frage stellen** – die passendsten Abschnitte werden gesucht und zusammen
   mit der Frage an das Sprachmodell übergeben, das die Antwort formuliert

## Verwendete Technik

- [LangChain](https://www.langchain.com/) – Framework für die RAG-Kette
- [Ollama](https://ollama.com/) – lokale Sprach- und Embedding-Modelle
- [ChromaDB](https://www.trychroma.com/) – lokale Vektordatenbank

## Voraussetzungen

- Python 3.11+
- [Ollama](https://ollama.com/) installiert und gestartet

## Installation

```bash
pip install langchain_community langchain_text_splitters langchain_ollama langchain_chroma

# Modelle laden
ollama pull llama3.2:3b      # Sprachmodell für die Antworten
ollama pull all-minilm       # kleines Embedding-Modell (~46 MB)