Reconnaissance de champignons
==============================

Project Organization
------------

    ├── LICENSE
    ├── README.md          
    ├── data                <- Dossier en .gitignore
    │   ├── processed       <- Dossier de travail ou l'on a cree des dataframes train/test/val
    │   │   └── dataset_mushroom_classification_v002    <- Dossier avec les dataframes finaux
    │   └── raw             <- Dossier avec les fichiers csv en provenance de Mushroom Observer et Mycobank
    │
    ├── models             
    │   ├── Classification  <- Modele CNN final de determination de l'espece d'un champignon
    │   ├── classifier      <- Modele binaire de classification Champignon / Pas Champignon
    │   └── detector        <- Modele YOLO entraine pour detecter les champignons au sein d'une image
    │
    ├── notebooks           <- Tous les notebooks qui ont ete crees au long du projet
    │   ├── 2-Ruben         <- Repertoire de travail de Ruben
    │   ├── 3-Mario         <- Repertoire de travail de Mario
    │   └── CodesFinaux     <- Tous les notebooks necessaires a la creation des datasets et a l'entrainement des modeles cf. Grille de Lecture ci-dessous
    │
    ├── references         
    │   └── ResearchPapers  <- Papiers de recherche relatifs au projet cf. bibliographie du rapport final
    │    
    ├── reports             <- Rapport d'exploration des donnees et rapport final
    │
    └── requirements.txt    <- Le fichier requirements pour utiliser le notebook final-workflow


### GRILLE DE LECTURE DES NOTEBOOKS FINAUX ###

Nous allons decrire brievement l'enchainement des notebooks ainsi que leurs principales fonctionnalités

1.2-vincent-data-consistency
    verification de la coherence des donnees entre les deux versions des dataframes (base primaire / base secondaire)
    creation d'une ligne par observation pour chaque image lui correspondant
    
    Inputs : observations_1pGi0.csv     <- base primaire
             observations.csv           <- base secondaire
             names.csv                  <- correspondance observation / nom pour la base secondaire
             images_observations.csv    <- correspondance observation / id des images pour la base secondaire
                                    
    Ouputs : observations_avec_images_multiples.csv <- dataframe avec une ligne par image pour toutes les images de toutes les observations

1.2.1-vincent-MBlist
    Integration et nettoyage des donnes issues de MycoBank (MBlist) pour produire un dataframe cohérent apres traitement des doublons, verification de la correspondance des noms et l'ajustement des identifiants

    Inputs : MBlist.csv  <- donnees MycoBank
             names.csv
             observations_avec_images_multiples.csv
    
    Outputs : observations_avec_images_multiples_cleaned.csv    <- dataframe mis a jour
              table_correspondance_avec_classification.csv      <- table de correspondance nom / rang de taxonomie / classification
              MBlist_cleaned.csv                                <- données MycoBank apres suppression des doublons et ajustements
              MBlist_cleaned.csv                                <- données MycoBank apres suppression

1.2.2-vincent-ruben-classification-v2
    Transformation de la colonne Classification pour séparer les différents niveaux taxonomiques

    Inputs : observations_1pGi0.csv
             table_correspondance_avec_classification.csv
             observations_avec_images_multiples_cleaned.csv
    
    Outputs : table_correspondance_avec_classification_complete.csv         <- table avec un niveau de taxonomie par colonne
              observations_avec_images_multiples_cleaned_classification.csv <- dataframe mis a jour

1.2.3-vincent-test-regroupement
    Analyse de la distribution des images par niveau de taxonomie (Family, Genus, Species, Subspecies)

    Inputs : observations_avec_images_multiples_cleaned_classification.csv

    Outputs : observations_avec_images_multiples_cleaned_classification.csv

1.2.4-vincent-mario-photo-recovery
    Telechargement des images associees aux observations avec verification des erreurs

    Inputs : observations_avec_images_multiples_cleaned_classification.csv
             list_err_404.pkl                                               <- si on a executer le notebook plusieurs fois on recupere la liste sauvegardee
    
    Outputs : photos_{i}.feather    <- fichiers contenant les images (par blocs de 100,000) avec i de 0 à 15
              list_err_404.pkl      <- liste des URLs des images qui n'ont pas pu etre recuperees

2.0-check-duplicates
    Detection des images en double

    Inputs : photos_{i}.feather

    Outputs : duplicate_images.pkl  <- dictionnaire des hash MD5 des images en doubles avec les image_id correspondants

2.1-creation-list-duplicates
    Classement des images dupliquees en catégories "keep", "drop", "uncertain" et création d'une liste d'images à supprimer

    Inputs : duplicate_images.pkl
             observations_avec_images_multiples_cleaned_classification.csv
    
    Outputs : list_duplicate_to_drop.pkl    <- liste des IDs d'images à supprimer (catégories "drop" et "uncertain")

2.2-vincent-images-JPG.ipynb
    Sauvegarde des images contenues dans les fichiers feather en tant que fichier JPG de taille 224x224

    Inputs : photos_{i}.feather

    Ouputs : repertoire c:/images contenant tous les fichiers JPG

2.3-check_anomalies_observations
    Creation d'une liste d'images en anomalie en utilisant un autoencoder sur toutes les images d'une meme observation si elle a plus de 10 images

    Inputs : observations_avec_images_multiples_cleaned_classification.csv
             list_duplicate_to_drop.pkl
             images dans le répertoire c:/images
    
    Outputs : list_anomalous_images_observations.pkl    <- liste des IDs d'images en anomalies

2.4-check_anomalies_text_names
    Creation d'une liste d'images en anomalie en utilisant un autoencoder par name_id ayant au moins 20 images et pour les name_id ayant plus d'une observation

    Inputs : observations_avec_images_multiples_cleaned_classification.csv
             list_duplicate_to_drop.pkl
             list_anomalous_images_observations.pkl
             dico_anomalous_images_text_name_done.pkl <- si on a executer le notebook plusieurs fois on recupere le dictionnaire sauvegarde
             images dans le répertoire c:/images
    
    Outputs : dico_anomalous_images_text_name_done.pkl  <- dictionnaire contenant les anomalies pour chaque name_id
              list_anomalous_images.pkl                 <- liste consolidee de toutes les anomalies detectees

2.5-test_traitement_data-Pascal
    Creation d'un fichier css de classification uniforme des espèces a partir des donnees issues des deux bases primaire et secondaire
    Cette etape ayant ete realisee a l'aide de macros et de filtres sous Excel il n'y a pas de notebook y correspondant
    
    Inputs : observations_1pGi0.csv     <- base primaire
             observations.csv           <- base secondaire

    Outputs : test_traitement_data-Pascal.csv <- Fichier de la taxonomie complete et uniforme (1 seule par espece) 

3.0-vincent-open-images-download
    Telecharchement des images de Open Images V7 et creation de datasets train / test avec deux classes Mushroom / Not Mushroom

    Inputs : classes.csv    <- fichier conteant la liste des classes d'Open Images V7 prealablement telecharge avec fiftyone

    Outputs : /data/processed/mushrooms     <- repertoire contenant toutes les images de classe Mushroom du dataset Train d'Open Images V7 i.e. 1893
              /data/processed/non_mushrooms <- repertoire contenant 2000 images tirees au hasard dont la classe n'est pas Mushroom
              /data/train/mushrooms         <- repertoire apres split train_test_split(mushrooms, test_size = 0.2, random_state = 42)
              /data/train/non_mushrooms     <- repertoire apres split train_test_split(not mushrooms, test_size = 0.2, random_state = 42)
              /data/test/mushrooms          <- repertoire apres split train_test_split(mushrooms, test_size = 0.2, random_state = 42)
              /data/test/non_mushrooms      <- repertoire apres split train_test_split(not mushrooms, test_size = 0.2, random_state = 42)

3.1-vincent-open-images-CNN-mushroom_or_not_mushroom-larger-L2-DropOut
    Entrainement et sauvegarde du modele de classification Mushroom / Not Mushroom
    CNN 32/64/128 - kernel (3, 3) - MaxPooling (2, 2) - 20% Dropout - L2 10-4 | Dense 256 - 40% Dropout - L2 10-4 | Output Dense 2 classes

    Inputs : /data/train/
             /data/test/
    
    Outputs : mushroom_classifier.h5    <- modele entraine sur 200 epochs et sauvegarde avec ModelCheckPoint 'val_accuracy', save_best_only = True

4.0-ruben-recuperation_images_champignons_annotees
    Préparation de datasets d'entrainement en vue d'entrainement d'un modèle de détection de champignon
    Téléchargement d'images de champignons annotés de base de données Open Images V7

    Outputs : 
        /data/processed/detector/open-image/images/train        <- répertoire contenant 1782 images train au format .jpg
        /data/processed/detector/open-image/labels/train        <- répertoire contenant 1782 labels     train au format .jpg
        /data/processed/detector/open-image/images/validation   <- répertoire contenant 226 images validation dans des fichiers .txt avec coordonées de détections au format YOLO
        /data/processed/detector/open-image/labels/validation   <- répertoire contenant 226 labels validation dans des fichiers .txt avec coordonées de détections au format YOLO

4.1-Fitting_mushroom_detector_v001
    Entrainement d’un modele de detection d’objets base sur YOLO pour identifier des champignons au sein des images sur 100 epochs en utilisant des batchs de 32 images

    Inputs :
        yolo11n.pt      <- modele YOLOv11n pre-entraine
        dataset.yaml    <- Fichier de configuration des donnees d'entraînement
    
    Outputs :
        mushroom_detector_v001.pt   <- sauvegarde a la fin de l'entrainement dans le repertoire model/mushroom_detector_v001/weights
        last.pt                     <- sauvegarde au fur et a mesure de l'entrainement dans le repertoire model/mushroom_detector_v001/weights pour relancer l'entrainement en cas d'interruption

4.2-Tests_mushroom_detector_v001
    Test du modele YOLO de détection de champignons :
        - Detection des champignons avec un seuil de confiance (0.5 par défaut) et visualisation des résultats sous forme de grilles d’images annotees
        - Calcul des proportions de rejet pour chaque espece
        - Regroupement des especes selon leur detectabilite (easy, medium, hard) en fonction des seuils définis
        - Analyse de la proportion des images contenant des champignons detectes
        - Comparaison visuelle des images avant et apres le rognage

    Inputs : test_traitement_data_Pascal.csv
             photos_{i}.feather
             mushroom_detector_v001.mlpackage

    Outputs : graphiques au sein du notebook

5.0-Ruben-dataset_generator+classifier
    Creation des datasets train / val / test avec et sans oversampling (seulement pour train)
    Les principales etapes du processus sont :
        - elimination des champignons non superieurs, doublons et anomalies
        - detection par le modele YOLO puis crop
        - filtres sur les images en terme (blur, luminosité, taille)
        - tri champignon / pas champignon par le modele classifier
        - ajout d'images par augmentation pour le dataset train_withOS
    
    Inputs : test_traitement_data_Pascal.csv
             photos_{i}.feather
             list_duplicate_to_drop.pkl
             list_anomalous_images.pkl
             mushroom_detector_v001.pt
             mushroom_classifier.h5
    
    Outputs : dataset_mushroom_classification_v002  <- repertoire dans /data/processed contenant les fichiers outputs
              df.csv                                <- dataframe final contentant les images avant split et oversampling
              test_df                               <- dataset test apres split train_test_split df test_size = 0.2 stratify = 'labels', random_state = 42
              train_noOS.csv                        <- dataset train apres split train_test_split train_df test_size = 0.25 stratify = 'labels' random_state = 42
              val_df                                <- dataset val apres split train_test_split train_df test_size = 0.25 stratify = 'labels', random_state = 42
              train_withOS.csv                      <- dataset train apres oversampling de train_noOS.csv
              class_weights_noOS.pkl                <- dictionnaire des poids du dataset sans aversampling
              class_weights_withOS.pkl              <- dictionnaire des poids du dataset avec aversampling
              train_noOS.tfrecord                   <- dataset train sans oversampling au format tfrecord
              train_withOS.tfrecord                 <- dataset train avec oversampling au format tfrecord
              test.tfrecord                         <- dataset test au format tfrecord
              val.tfrecord                          <- dataset val au format tfrecord

5.1-extraction-dictionnaire-dataset-labels
    Extraction des noms et des labels generes lors de la creation des datasets sous la forme d'un dictionnaire {label : espece}

    Inputs : train_noOS.csv

    Ouputs : dict_labels.pkl    <- dictionnaire dans le repertoire /models/Classification/

6.0-Ruben-TL-CodeFinal
    Entrainement d'un modele base sur EfficientNetV2B1 avec :
        - Degel des 100 dernieres couches
        - GlobalAveragePooling2D avant le rajout de couches supplementaires
        - Couche dense 1024 / Regularisation L2 avec 𝜆=0.001  / BatchNormalisation / 50% Dropout
        - Couche dense 512  / Regularisation L2 avec 𝜆=0.0001 / BatchNormalisation / 20% Dropout
        - Couche final avec les 798 labels
    Modele compile et entraine avec :
        - Adam / Learning Rate initial 0.001
        - ReduceLROnPlateau sur 'val_loss' / factor 0.5 / patience 3 epochs / min_delta 0.001 / min_lr 1e-7
        - EarlyStopping sur 'val_loss'/ patience 10 epochs / min_delta 0.001 / restore_best_weights False
        - ModelCheckpoint sur 'val_accuracy' / save_best_only True / save_weights_only False / mode = 'max'
    
    Inputs : train_withOS.tfrecord
             val.tfrecord
             class_weights_withOS.pkl
    
    Outputs : CNN_Final.keras <- modele avec la meilleure val_accuracy sauvegarde dans le repertoire /models/Classification/

6.1-mario-predictions
    Prediction des classes sur le dataset test et creation de graphiques pour le rapport

    Inputs : CNN_Final.keras
             dict_labels.pkl
             test.csv
    
    Outputs : Predictions
              Statistiques par classe
              Visusalisation

6.2-ruben-interpretabilite
    GRAD-CAM du model sur des images de dataset test

    Inputs : CNN_Final.keras
             test.csv
    
    Outputs : Visusalisations GRAD-CAM

7.0-final-workflow
    Notebook de demonstration pour determiner l'espece d'un champignon a partir de son nom

    Inputs : 658.jpg                    <- exemple d'image dans le repertoire temp mais qui peut etre remplacer en modifiant la variable img_path
             mushroom_classifier.h5     <- modele classifier
             mushroom_detector_v001.pt  <- modele YOLO
             XXX                        <- modele CNN
             names.csv                  <- dataframe avec correspondance nom / ID sur le site Mushroom Observer, le fichier a ete enregistre dans references pour le bon fonctionnement du notebook
             dict_labels.pkl            <- dictionnaire {label : espece}
    
    Outputs : visualisation image originale
              detection du ou des champignon(s) au sein de l'image
              crop de l'image autour du champignon avec le meilleur score de detection
              affichage de l'image cropee
              classification champignon ou pas avec le probabilite associee de l'image cropee
              determination de l'espece du champignon
              creation du lien vers la page Mushroom Observer si elle existe
              creation du lien vers la page Wikipedia si elle existe
