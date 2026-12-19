# Assistant multi-agents de recherche scientifique
Projet 11, module IA avancée.

## Objectif
À partir d'un sujet ou de PDF, produire une revue de littérature : analyse, comparaison, pistes de recherche, citations, et questions-réponses sur les articles.

## Architecture
```mermaid
graph LR
  U[Sujet / PDF] --> R[Agent Recherche] --> A[Agent Analyse] --> C[Agent Comparaison] --> W[Agent Rapport]
  R --> DB[(ChromaDB)]
  DB --> A
  DB --> Q[Questions-réponses]
```
LangGraph orchestre les quatre agents (graphe séquentiel).

**Technologies** : Python, LangGraph, LangChain (Ollama), ChromaDB (embeddings HuggingFace all-MiniLM-L6-v2), PyMuPDF, API arXiv, Streamlit.

## Étapes de réalisation
1. Extraction des PDF et indexation par blocs avec numéro de page.
2. Agent de recherche arXiv.
3. Agents d'analyse, de comparaison et de rapport.
4. Vérification automatique des citations.
5. Interface Streamlit.

## Installation et exécution
Prérequis : Python 3.10+ et [Ollama](https://ollama.com).
```bash
ollama pull llama3.2
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Autre modèle : variable d'environnement `OLLAMA_MODEL`.

## Démonstration
Exemple d'exécution avec le sujet *« text-to-SQL small language models »* (2 articles arXiv, modèle `llama3.2`) :

### Rapport généré
![Rapport de revue de littérature](docs/01_rapport.png)

### Tableau de comparaison
![Tableau comparatif des articles](docs/02_comparaison.png)

### Questions-réponses sur les articles
![Interface de questions-réponses](docs/03_questions.png)

## Limites
- PDF scannés, tableaux et équations mal pris en charge.
- Seuls quelques extraits de chaque article sont analysés.
- La vérification contrôle la page citée, pas la fidélité du contenu : à relire.
- Les citations par affirmation ne sont pas garanties avec un petit modèle ; les pages listées sont les extraits consultés, pas une preuve.
- Les pistes de recherche sont des suggestions.
- Le modèle local peut mélanger les articles dans l'onglet Questions ; vérifier les réponses dans les PDF.
- La pertinence des articles dépend de la recherche arXiv ; un sujet précis et courant donne de meilleurs résultats.
