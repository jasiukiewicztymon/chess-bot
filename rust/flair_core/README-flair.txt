FLAIR — moteur d'échecs UCI
===========================

Contenu du dossier :
  flair / flair.exe      le moteur (protocole UCI)
  flair.onnx             le réseau de neurones « moy » (5,8 M paramètres)
  onnxruntime…           la bibliothèque qui fait tourner le réseau (ne pas déplacer)
  book.json.gz           livre d'ouvertures (parties de joueurs 2400+)
  syzygy/                (facultatif) tables de finales Syzygy à 5 pièces ou moins, à ajouter soi-même

Utilisation : dans une interface d'échecs (En Croissant, Cute Chess, Arena, Banksia, Nibbler…),
« ajouter un moteur » puis choisir l'exécutable flair. Ou avec lichess-bot.

Accélérateur : Flair choisit tout seul le meilleur disponible (option Device = auto) :
  - Windows : n'importe quelle carte graphique via DirectML, sinon le processeur
  - macOS Apple Silicon : Neural Engine / GPU via Core ML
  - Linux : GPU NVIDIA via CUDA si CUDA 12 et cuDNN sont installés, sinon le processeur
On peut le forcer : Device = cuda, directml, coreml, ane ou cpu.

Force : elle dépend du nombre de positions que la machine évalue par seconde.
  - MacBook Air M4 (Neural Engine), 1 s par coup : ~3000 sur l'échelle de Stockfish limité
  - avec une bonne carte graphique : au moins autant
  - processeur seul : plus faible à temps égal (plusieurs fois moins de calcul par seconde).
    Pour garder la même force sur une machine lente, fixez le calcul plutôt que le temps :
    option MaxNodes (ex. 7000 ≈ 1 s sur le M4) : mêmes coups, simplement plus lents à venir.

macOS : si le système refuse d'ouvrir le moteur (« développeur non identifié »), dans le Terminal :
  xattr -dr com.apple.quarantine chemin/vers/le/dossier

Source et mesures : https://github.com/jasiukiewicztymon/chess-bot
