# Système de recommandation de livres

Ce projet est une application Streamlit qui implémente un système de recommandation de livres basé sur le filtrage collaboratif item-item.

## Description

L'application propose des recommandations personnalisées en utilisant le dataset Book-Crossing. Elle fonctionne avec deux modes :

- **Utilisateur existant** : l'utilisateur sélectionne un profil existant et reçoit des recommandations basées sur ses notes.
- **Saisie manuelle** : l'utilisateur note quelques livres manuellement pour générer des recommandations.

L'interface inclut également des diagnostics pour afficher un échantillon de la matrice utilisateur-livre et un aperçu de la similarité item-item.

## Source des données

Le dataset de référence utilisé pour ce projet est le dataset **Book-Crossing** disponible sur Kaggle :

https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset

## Fichiers principaux

- `app.py` : application Streamlit et interface utilisateur.
- `recommender.py` : logique de calcul des recommandations.
- `books.csv` : données des livres et URLs des images.
- `ratings.csv` : notes des utilisateurs pour les livres.
- `users.csv` : informations sur les utilisateurs.
- `requirements.txt` : dépendances Python.

## Fonctionnement

L'algorithme se base sur le filtrage collaboratif item-item avec similarité cosinus.

1. Les données `books.csv` et `ratings.csv` sont chargées et normalisées.
2. Les notes sont fusionnées avec les informations sur les livres.
3. Les livres sont représentés sous forme de vecteurs d'utilisateurs.
4. La similarité cosinus est calculée entre livres.
5. Les recommandations sont générées en agrégeant les similarités pondérées par les notes de l'utilisateur.

## Installation

1. Ouvrir une console dans le dossier du projet :

```bash
cd "C:\Users\HD\Desktop\TP_Streamlit"
```

2. Créer et activer un environnement virtuel :

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Exécution

Lancer l'application Streamlit avec la commande :

```bash
.\.venv\Scripts\streamlit.exe run app.py
```

Puis ouvrir l'URL affichée dans le navigateur, généralement `http://localhost:8501`.

## Utilisation

- Dans le mode **Utilisateur existant**, sélectionnez un utilisateur puis cliquez sur `Recommander`.
- Dans le mode **Saisie manuelle**, notez des livres et cliquez sur `Recommander manuellement`.
- Consultez les sections de diagnostic pour visualiser les matrices et comprendre les recommandations.

## Dépendances

- `streamlit`
- `pandas`
- `numpy`
- `scikit-learn`
- `scipy`

## Remarques

- Le dataset Book-Crossing contient des images de couverture via des URLs Amazon.
- Le projet utilise une approche sparse pour éviter les problèmes mémoire sur de grands jeux de données.

## Auteur

Projet développé pour un TP de système de recommandation de livres.
