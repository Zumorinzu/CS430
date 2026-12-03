# Vibe Coding Reflection

Each student documents **three** real interactions with the AI coding assistant. Fill these in from your own
experience: what you actually typed, what came back, and what you did. At least one team example must be a
problem you ran into and how you solved it.

Ideas of real moments to write about (use only the ones that truly happened to you):
- Choosing the project idea and an AI model that needs no API key.
- Getting the app to run on your own computer (installing packages, downloading the model).
- Testing with your own photos and noticing wrong or low-confidence predictions.
- An error you hit (e.g., model download failed, upload rejected, database not saving) and how you fixed it.
- Asking the AI to explain a part of the code you did not understand (e.g., preprocessing, softmax, SQL).
- Asking for UI improvements.

---

## [Brian Williams]

### Interaction 1
- **What I wanted: I wanted it to make a sample project of an image classifier to use as a starting point**
- **What I asked: I gave it all of the project requirements and guidelines, along with what project I wanted it to do**
- **What happened: It generated an image classifier and UI using a host with 1,000 categories, a script to perform the training, and a script to setup everything**
- **What I did next: Next I focused on making more categories so it could identify more images**

### Interaction 2
- **What I wanted: I wanted to add 49,000 more categories so that the image classifier can work for more niche objects**
- **What I asked: I asked it if it could rewrite the program and use CLIP to get the 50,000 categories and to retrain everything**
- **What happened: It was able to rewrite the project and create a new setup script to run to train the categories(it takes a few minutes)**
- **What I did next: After that I worked on increasing the accuracy by reducing the duplicate categories**

### Interaction 3
- **What I wanted: I wanted to reduce the duplicate categories and increase the accuracy percentage for the guesses(originally it would be extremely low even for correct guesses)**
- **What I asked: "When I classify images, the percentages are extremely low even for correct guesses. Can you reduce the number of categories such that the duplicates and overlapping categories are removed(ie. earlobe, ear lobe, ecxternal ear, and outer ear are all just ear)"**
- **What happened: It removed a large amount of the duplicated labels, and merged labels that were really similar**
- **What I did next: After it updated, I reran the code where it merged around 30,000 categories into around 17,000, and reran the app for more testing**

---

## Team problem and how we solved it
(Required: describe one problem the team encountered and how you worked through it.)

One problem that I ran into both before and after adding the 49,000 labels was the accuracy. Initially, the accuracy values were really high(50% and higher) for the 1,000 labels regardless of if the answer was wrong or not, whereas the accuracy of the 50,000 categories would always be super low even for correct guesses. To somewhat solve this issue, I had the model reduce the number of redundant categories(ie. earlobe, ear lobe, inner ear, outer ear) and have them all connect to one more general category. This allowed for the accuracy to increase, and made the top 5 guesses less ambiguous.
