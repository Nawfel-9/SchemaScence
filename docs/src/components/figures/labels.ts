/** French labels for the figures. The build stops if a label has no translation. */
export const labels: Record<string, string> = {
  Diagram: 'Schéma', 'Symbols found': 'Symboles trouvés', Graph: 'Graphe', valve: 'vanne', tank: 'réservoir', controller: 'régulateur', sensor: 'capteur',
  Question: 'Question', 'What does the controller operate?': 'Que commande le régulateur ?', 'read in the picture, or found in the graph': 'lu dans l’image, ou trouvé dans le graphe', 'both answers are recorded, with their source': 'les deux réponses sont gardées, avec leur source', 'the valve': 'la vanne',
  '1,296 pixels': '1 296 pixels', 'a symbol near the border': 'un symbole près du bord', 'is complete in at least one square': 'est entier dans au moins un carré', '768 × 768 pixels per square': '768 × 768 pixels par carré', 'at least 20% shared with the next one': 'au moins 20 % en commun avec le suivant',
  'Symbols seen twice are merged': 'Les symboles vus deux fois sont fusionnés', 'if their boxes overlap by more than 40%': 'si leurs cadres se recouvrent à plus de 40 %',
  'Cut out and number': 'Découper et numéroter', '★ valve': '★ vanne', 'Ask the model': 'Demander au modèle', 'Which are connected': 'Lesquels sont reliés', 'to ★ by a pipe, wire': 'à ★ par un tuyau,', 'or line?': 'un fil ou une ligne ?', 'Add the links': 'Ajouter les liens',
  'What is this?': 'Qu’est-ce que c’est ?', 'How many?': 'Combien ?', 'What is linked to what?': 'Qu’est-ce qui est relié à quoi ?', 'Is something missing?': 'Manque-t-il quelque chose ?', 'Which value?': 'Quelle valeur ?',
  'reading the picture': 'lecture de l’image', 'using the graph': 'par le graphe', 'correct answers': 'réponses justes',
  'Symbols found in each diagram': 'Symboles trouvés par schéma', 'diagram number; crosses mark empty graphs': 'numéro du schéma ; croix : graphe vide', 'Correct answers': 'Réponses justes', 'graph available': 'graphe présent', 'empty graph': 'graphe vide', picture: 'image', graph: 'graphe',
};
export const same = /^(?:[a-c]|PT|PIC)$/;
export const patterns: [RegExp, string][] = [[/^(\d+)%$/, '$1 %'], [/^(\d+) questions$/, '$1 questions']];
export const altFr: Record<number, string> = {
  1: 'Un schéma de régulation de pression. Le programme détoure quatre symboles, les relie dans un graphe et répond à une question avec l’image ou avec le graphe.',
  2: 'Un schéma de 1296 sur 832 pixels couvert par quatre carrés de 768 pixels qui se recouvrent.',
  4: 'Autour d’un symbole, le programme découpe une zone, numérote les voisins et demande lesquels sont reliés.',
  5: 'Pour chaque type de question, lire l’image est au moins aussi bon qu’utiliser le graphe. L’écart est le plus grand pour les liaisons et le comptage.',
  6: 'Six schémas sur quinze donnent un graphe vide. Quand un graphe existe, l’utiliser est moins précis que lire l’image.',
};
