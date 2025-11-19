import sys
import cv2
import pandas as pd
import numpy as np
import random
from deap import base, creator, tools, algorithms
from joblib import Parallel, delayed

sys.path.append("../")
from src.utils.pdf_tools import create_path_with_filename
from src.utils.image_tools import (
    sketch_or_label_level,
    blurred_level,
    brightness_level,
    borders_level,
)


def evaluate(individual, target_count, sketch, blurred, brightness, borders):
    """
    Fonction d'évaluation de l'individu

    Parameters
    ----------
    individual : list / Liste des paramètres de l'individu
    target_count : int / Nombre d'images valides souhaité
    sketch : numpy.ndarray / niveau de pixels blancs de l'image
    blurred : numpy.ndarray / niveau de flou de l'image
    brightness : numpy.ndarray / niveau de luminosité de l'image
    borders : numpy.ndarray / niveau de netteté des bords de l'image

    Returns
    -------
    tuple / Tuple contenant la différence entre le nombre d'images valides et le nombre d'images souhaité
    """
    (
        sketch_threshold,
        blur_threshold,
        dark_threshold,
        bright_threshold,
        border_threshold,
    ) = individual

    valid_mask = (
        (sketch > sketch_threshold)
        & (blurred > blur_threshold)
        & (brightness < dark_threshold)
        & (brightness > bright_threshold)
        & (borders < border_threshold)
    )

    valid_image_count = np.sum(valid_mask)

    return (abs(valid_image_count - target_count),)


def clamped_uniform(mean, std):
    """
    Fonction de génération de valeur aléatoire dans un intervalle donné par une moyenne et un écart-type

    Parameters
    ----------
    mean : float / Moyenne de l'intervalle
    std : float / Ecart-type de l'intervalle

    Returns
    -------
    float / Valeur aléatoire générée
    """
    value = np.random.uniform(mean - std, mean + std)
    return max(0, min(1, value))


def run_GA(
    target_count,
    sketch,
    blurred,
    brightness,
    borders,
    mean_sketch,
    std_sketch,
    mean_blurred,
    std_blurred,
    mean_brightness,
    std_brightness,
    mean_borders,
    std_borders,
    last_best_individual=None,
    verbose=False,
):
    """
    Fonction de lancement de l'algorithme génétique

    Parameters
    ----------
    target_count : int / Nombre d'images valides souhaité
    sketch : numpy.ndarray / niveau de pixels blancs de l'image
    blurred : numpy.ndarray / niveau de flou de l'image
    brightness : numpy.ndarray / niveau de luminosité de l'image
    borders : numpy.ndarray / niveau de netteté des bords de l'image
    mean_sketch : float / Moyenne du niveau de pixels blancs de l'image
    std_sketch : float / Ecart-type du niveau de pixels blancs de l'image
    mean_blurred : float / Moyenne du niveau de flou de l'image
    std_blurred : float / Ecart-type du niveau de flou de l'image
    mean_brightness : float / Moyenne du niveau de luminosité de l'image
    std_brightness : float / Ecart-type du niveau de luminosité de l'image
    mean_borders : float / Moyenne du niveau de netteté des bords de l'image
    std_borders : float / Ecart-type du niveau de netteté des bords de l'image
    last_best_individual : list / Liste des paramètres de l'individu optimal de la génération précédente (default is None)
    verbose : bool / Affichage des logs (default is False)

    Returns
    -------
    list / Liste des paramètres de l'individu optimal
    """
    # on definit notre algorithme genetique
    if "FitnessMin" not in dir(creator):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    # on definit les attributs en utilisant les moyennes et les ecart types des colonnes du dataframe
    toolbox.register("attr_sketch", clamped_uniform, mean_sketch, std_sketch)
    toolbox.register("attr_blur", clamped_uniform, mean_blurred, std_blurred)
    toolbox.register("attr_dark", clamped_uniform, mean_brightness, std_brightness)
    toolbox.register("attr_bright", clamped_uniform, mean_brightness, std_brightness)
    toolbox.register("attr_border", clamped_uniform, mean_borders, std_borders)

    # on cree une fonction d'initialisation des individus
    def custom_init():
        return (
            toolbox.attr_sketch(),
            toolbox.attr_blur(),
            toolbox.attr_dark(),
            toolbox.attr_bright(),
            toolbox.attr_border(),
        )

    # on definit un individu et une population
    toolbox.register("individual", tools.initIterate, creator.Individual, custom_init)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)

    # on cree une fonction de mutation qui utilise une distribution gaussienne mais qui ne depasse pas les bornes 0 et 1
    def custom_mutate(individual, mu, sigma, indpb):
        tools.mutGaussian(individual, mu, sigma, indpb)
        for i in range(len(individual)):
            individual[i] = max(0, min(1, individual[i]))
        return (individual,)

    toolbox.register("mutate", custom_mutate, mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register(
        "evaluate",
        evaluate,
        target_count=target_count,
        sketch=sketch,
        blurred=blurred,
        brightness=brightness,
        borders=borders,
    )

    population_size = 200
    ngen = 100
    cxpb = 0.5
    mutpb = 0.2

    if last_best_individual is not None:
        population = toolbox.population(n=population_size - 1)
        population.append(last_best_individual)
    else:
        population = toolbox.population(n=population_size)

    algorithms.eaSimple(population, toolbox, cxpb, mutpb, ngen, verbose=verbose)

    return tools.selBest(population, 1)[0]


def extract_id_from_best_individual(
    best_individual, image_ids, sketch, blurred, brightness, borders
):
    """
    Fonction d'extraction des identifiants des images valides à partir des paramètres de l'individu optimal

    Parameters
    ----------
    best_individual : list / Liste des paramètres de l'individu optimal
    image_ids : numpy.ndarray / Identifiants des images
    sketch : numpy.ndarray / niveau de pixels blancs de l'image
    blurred : numpy.ndarray / niveau de flou de l'image
    brightness : numpy.ndarray / niveau de luminosité de l'image
    borders : numpy.ndarray / niveau de netteté des bords de l'image

    Returns
    -------
    list / Liste des identifiants des images valides
    """
    (
        sketch_threshold,
        blur_threshold,
        dark_threshold,
        bright_threshold,
        border_threshold,
    ) = best_individual

    valid_mask = (
        (sketch > sketch_threshold)
        & (blurred > blur_threshold)
        & (brightness < dark_threshold)
        & (brightness > bright_threshold)
        & (borders < border_threshold)
    )

    return image_ids[valid_mask].astype(int).tolist()


def run_GA_until_target(
    target_count,
    sketch,
    blurred,
    brightness,
    borders,
    mean_sketch,
    std_sketch,
    mean_blurred,
    std_blurred,
    mean_brightness,
    std_brightness,
    mean_borders,
    std_borders,
    image_ids,
    verbose=False,
    return_thresholds=False,
):
    """
    Fonction de lancement de l'algorithme génétique jusqu'à obtenir le nombre d'images valides souhaité

    Parameters
    ----------
    target_count : int / Nombre d'images valides souhaité
    sketch : numpy.ndarray / niveau de pixels blancs de l'image
    blurred : numpy.ndarray / niveau de flou de l'image
    brightness : numpy.ndarray / niveau de luminosité de l'image
    borders : numpy.ndarray / niveau de netteté des bords de l'image
    mean_sketch : float / Moyenne du niveau de pixels blancs de l'image
    std_sketch : float / Ecart-type du niveau de pixels blancs de l'image
    mean_blurred : float / Moyenne du niveau de flou de l'image
    std_blurred : float / Ecart-type du niveau de flou de l'image
    mean_brightness : float / Moyenne du niveau de luminosité de l'image
    std_brightness : float / Ecart-type du niveau de luminosité de l'image
    mean_borders : float / Moyenne du niveau de netteté des bords de l'image
    std_borders : float / Ecart-type du niveau de netteté des bords de l'image
    image_ids : numpy.ndarray / Identifiants des images

    Returns
    -------
    list / Liste des identifiants des images valides
    """
    best_individual = run_GA(
        target_count,
        sketch,
        blurred,
        brightness,
        borders,
        mean_sketch,
        std_sketch,
        mean_blurred,
        std_blurred,
        mean_brightness,
        std_brightness,
        mean_borders,
        std_borders,
        verbose=verbose,
    )
    # on relance l'algorithme tant qu'on a pas le nombre d'images valides souhaite
    if best_individual.fitness.values[0] > 0:
        while best_individual.fitness.values[0] > 0:
            if verbose:
                print("best individual", best_individual.fitness.values[0])
            best_individual = run_GA(
                target_count,
                sketch,
                blurred,
                brightness,
                borders,
                mean_sketch,
                std_sketch,
                mean_blurred,
                std_blurred,
                mean_brightness,
                std_brightness,
                mean_borders,
                std_borders,
                last_best_individual=best_individual,
                verbose=verbose,
            )

    list_id = extract_id_from_best_individual(
        best_individual, image_ids, sketch, blurred, brightness, borders
    )
    if return_thresholds:
        thresholds_dict = {
            "sketch_threshold": best_individual[0],
            "blur_threshold": best_individual[1],
            "dark_threshold": best_individual[2],
            "bright_threshold": best_individual[3],
            "border_threshold": best_individual[4],
        }
        return list_id, thresholds_dict
    else:
        return list_id


def get_scores(image):
    """
    Fonction de récupération des scores de l'image

    Parameters
    ----------
    image : numpy.ndarray / Image à analyser

    Returns
    -------
    tuple / Tuple contenant les scores de l'image
    """
    sketch_score = sketch_or_label_level(image)
    blur_score = blurred_level(image)
    brightness_score = brightness_level(image)
    border_score = borders_level(image)
    return (sketch_score, blur_score, brightness_score, border_score)


def extract_scores(individual):
    """
    Fonction d'extraction des scores de l'individu

    Parameters
    ----------
    individual : list / Liste des paramètres de l'individu

    Returns
    -------
    tuple / Tuple contenant les scores de l'individu
    """
    scores = individual[0]
    sketch_score = scores[0]
    blur_score = scores[1]
    brightness_score = scores[2]
    border_score = scores[3]
    return sketch_score, blur_score, brightness_score, border_score


def extract_thresholds(individual):
    """
    Fonction d'extraction des seuils de l'individu

    Parameters
    ----------
    individual : list / Liste des paramètres de l'individu

    Returns
    -------
    tuple / Tuple contenant les seuils de l'individu
    """
    thresholds = individual[2]
    sketch_threshold = thresholds[0]
    blur_threshold = thresholds[1]
    dark_threshold = thresholds[2]
    bright_threshold = thresholds[3]
    border_threshold = thresholds[4]
    return (
        sketch_threshold,
        blur_threshold,
        dark_threshold,
        bright_threshold,
        border_threshold,
    )


def modify_image(image, params):
    """
    Fonction de modification de l'image

    Parameters
    ----------
    image : numpy.ndarray / Image à modifier
    params : dict / Dictionnaire des paramètres de modification

    Returns
    -------
    numpy.ndarray / Image modifiée
    """
    if "brightness_contrast" in params:
        alpha, beta = params["brightness_contrast"]
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    if "borders" in params:
        kernel = params["borders"]
        image = cv2.filter2D(image, -1, kernel)
    return image


def get_random_kernel():
    """
    Fonction de génération aléatoire de noyau de convolution

    Returns
    -------
    numpy.ndarray / Noyau de convolution généré
    """
    predefined_kernels = [
        np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),  # Sharpen
        np.array([[1, 1, 1], [1, -7, 1], [1, 1, 1]]),  # Edge enhancement
        np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]),  # Another sharpen
        np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]),  # Edge detection
        np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16,  # Gaussian blur
        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]) / 9,
    ]  # Box blur
    if random.random() < 0.5:
        return random.choice(predefined_kernels)
    else:
        kernel = np.random.randn(3, 3)
        kernel /= np.sum(np.abs(kernel))
        return kernel


def mutate(initial_image, individual, mutation_rate):
    """
    Fonction de mutation de l'individu

    Parameters
    ----------
    initial_image : numpy.ndarray / Image initiale
    individual : list / Liste des paramètres de l'individu
    mutation_rate : float / Taux de mutation

    Returns
    -------
    list / Liste des paramètres de l'individu muté
    """
    if random.random() > mutation_rate:
        return individual

    sketch_score, blur_score, brightness_score, border_score = extract_scores(
        individual
    )
    params = individual[1]
    (
        sketch_threshold,
        blur_threshold,
        dark_threshold,
        bright_threshold,
        border_threshold,
    ) = extract_thresholds(individual)

    mutation_types = []

    if (
        sketch_score <= sketch_threshold
        or blur_score <= blur_threshold
        or brightness_score <= bright_threshold
        or brightness_score >= dark_threshold
        or border_score >= border_threshold
    ):
        mutation_types.append("brightness_contrast")
        mutation_types.append("borders")

    if not mutation_types:
        return individual

    mutation_type = random.choice(mutation_types)
    if mutation_type == "brightness_contrast":
        alpha = random.uniform(0.5, 1.5)
        beta = random.randint(-50, 50)
        params["brightness_contrast"] = (alpha, beta)
    else:
        params["borders"] = get_random_kernel()

    image = modify_image(initial_image, params)
    scores = get_scores(image)
    return (
        scores,
        params,
        (
            sketch_threshold,
            blur_threshold,
            dark_threshold,
            bright_threshold,
            border_threshold,
        ),
    )


def crossover(initial_image, parent1, parent2):
    """
    Fonction de croisement de deux individus

    Parameters
    ----------
    initial_image : numpy.ndarray / Image initiale
    parent1 : list / Liste des paramètres du parent 1
    parent2 : list / Liste des paramètres du parent 2

    Returns
    -------
    tuple / Tuple contenant les scores, les paramètres et les seuils de l'individu enfant
    """
    parent1_params = parent1[1]
    parent2_params = parent2[1]

    child_params = {}
    for key in parent1_params:
        if key in parent2_params:
            if random.random() < 0.5:
                child_params[key] = parent1_params[key]
            else:
                child_params[key] = parent2_params[key]
        else:
            child_params[key] = parent1_params[key]
    for key in parent2_params:
        if key not in child_params:
            child_params[key] = parent2_params[key]

    child_scores = get_scores(modify_image(initial_image, child_params))

    return child_scores, child_params, parent1[2]


def tournament_selection(population, fitness_scores, tournament_size=3):
    """
    Fonction de sélection par tournoi

    Parameters
    ----------
    population : list / Liste des individus
    fitness_scores : list / Liste des scores de fitness
    tournament_size : int / Taille du tournoi

    Returns
    -------
    list / Liste des paramètres de l'individu sélectionné
    """
    selected_indices = random.sample(range(len(population)), tournament_size)
    selected_fitness_scores = [fitness_scores[i] for i in selected_indices]
    winner_index = selected_indices[
        selected_fitness_scores.index(max(selected_fitness_scores))
    ]
    return population[winner_index]


def roulette_wheel_selection(population, fitness_scores):
    """
    Fonction de sélection par roulette

    Parameters
    ----------
    population : list / Liste des individus
    fitness_scores : list / Liste des scores de fitness

    Returns
    -------
    list / Liste des paramètres de l'individu sélectionné
    """
    total_fitness = sum(fitness_scores)
    selection_probs = [score / total_fitness for score in fitness_scores]
    selected_index = random.choices(
        range(len(population)), weights=selection_probs, k=1
    )[0]
    return population[selected_index]


def select_parents(
    population, fitness_scores, selection_type="tournament", tournament_size=3
):
    """
    Fonction de sélection des parents

    Parameters
    ----------
    population : list / Liste des individus
    fitness_scores : list / Liste des scores de fitness
    selection_type : str / Type de sélection ('tournament' ou 'roulette')
    tournament_size : int / Taille du tournoi (default is 3)

    Returns
    -------
    list / Liste des paramètres des parents sélectionnés
    """
    new_population = []
    for _ in range(len(population)):
        if selection_type == "tournament":
            parent = tournament_selection(population, fitness_scores, tournament_size)
        elif selection_type == "roulette":
            parent = roulette_wheel_selection(population, fitness_scores)
        else:
            raise ValueError(
                "Invalid selection type. Choose 'tournament' or 'roulette'."
            )
        new_population.append(parent)
    return new_population


def adjust_mutation_rate(initial_mutation_rate, generation, total_generations):
    """
    Fonction d'ajustement du taux de mutation

    Parameters
    ----------
    initial_mutation_rate : float / Taux de mutation initial
    generation : int / Numéro de la génération
    total_generations : int / Nombre total de générations

    Returns
    -------
    float / Taux de mutation ajusté
    """
    # on diminue la mutation rate a chaque generation
    return initial_mutation_rate * (1 - (generation / total_generations))


def GA_upscaler(
    scalers,
    image_path,
    image_id,
    sketch_threshold,
    blur_threshold,
    dark_threshold,
    bright_threshold,
    border_threshold,
    generations=1000,
    population_size=100,
    mutation_rate=0.3,
    elitism_rate=0.1,
    convergence_threshold=1e-6,
    selection_type="tournament",
    tournament_size=3,
    last_best_parameters=None,
    verbose=True,
    patience=None,
):
    """
    Fonction d'upscaling de l'image par algorithme génétique

    Parameters
    ----------
    scalers : dict / Dictionnaire des scalers
    image_path : str / Chemin de l'image
    image_id : int / Identifiant de l'image
    sketch_threshold : float / Seuil de pixels blancs
    blur_threshold : float / Seuil de flou
    dark_threshold : float / Seuil de luminosité sombre
    bright_threshold : float / Seuil de luminosité claire
    border_threshold : float / Seuil de netteté des bords
    generations : int / Nombre de générations (default is 1000)
    population_size : int / Taille de la population (default is 100)
    mutation_rate : float / Taux de mutation (default is 0.3)
    elitism_rate : float / Taux d'élitisme (default is 0.1)
    convergence_threshold : float / Seuil de convergence (default is 1e-6)
    selection_type : str / Type de sélection ('tournament' ou 'roulette') (default is 'tournament')
    tournament_size : int / Taille du tournoi (default is 3)
    last_best_parameters : dict / Derniers paramètres optimaux (default is None)
    verbose : bool / Affichage des logs (default is True)
    patience : int / Patience (default is None)

    Returns
    -------
    tuple / Tuple contenant les scores, les paramètres et les seuils de l'individu optimal
    """

    # on definit les fonctions de transformation des features
    def transform_sketch(x):
        df = pd.DataFrame({"sketch": [x]})
        return scalers["sketch"].transform(df)[0][0]

    def transform_blurred(x):
        df = pd.DataFrame({"blurred": [x]})
        return scalers["blurred"].transform(df)[0][0]

    def transform_brightness(x):
        df = pd.DataFrame({"brightness": [x]})
        return scalers["brightness"].transform(df)[0][0]

    def transform_borders(x):
        df = pd.DataFrame({"borders": [x]})
        return scalers["borders"].transform(df)[0][0]

    # on definit la fonction de fitness
    def fitness(individual):
        if individual[0] is None:
            return 0

        sketch_score, blur_score, brightness_score, border_score = extract_scores(
            individual
        )
        (
            sketch_threshold,
            blur_threshold,
            dark_threshold,
            bright_threshold,
            border_threshold,
        ) = extract_thresholds(individual)

        sketch_diff = sketch_score - sketch_threshold
        blur_diff = blur_score - blur_threshold
        dark_diff = dark_threshold - brightness_score
        bright_diff = brightness_score - bright_threshold
        border_diff = border_threshold - border_score

        normalized_sketch_diff = transform_sketch(sketch_diff)
        normalized_blur_diff = transform_blurred(blur_diff)
        normalized_dark_diff = transform_brightness(dark_diff)
        normalized_bright_diff = transform_brightness(bright_diff)
        normalized_border_diff = transform_borders(border_diff)

        return (
            normalized_sketch_diff
            + normalized_blur_diff
            + normalized_dark_diff
            + normalized_bright_diff
            + normalized_border_diff
        )

    # on definit la fonction d'evaluation de la population
    def evaluate_population(population):
        fitness_scores = Parallel(n_jobs=-1)(
            delayed(fitness)(individual) for individual in population
        )
        return fitness_scores

    # si la patience n'est pas definie on la fixe a 1% du nombre de generations
    if patience is None:
        patience = int(generations * 0.01)

    img_path = create_path_with_filename(image_path, f"{image_id}.jpg")
    initial_image = cv2.imread(img_path)

    initial_scores = get_scores(initial_image)
    thresholds = (
        sketch_threshold,
        blur_threshold,
        dark_threshold,
        bright_threshold,
        border_threshold,
    )
    initial_individual = (initial_scores, {}, thresholds)

    # on initialise la population avec des individus mutés
    population = [
        mutate(initial_image, initial_individual, 1) for _ in range(population_size)
    ]
    if last_best_parameters:
        population[0] = (
            get_scores(modify_image(initial_image, last_best_parameters)),
            last_best_parameters,
            thresholds,
        )

    # on calcule les fitness de chaque individu
    fitness_scores = evaluate_population(population)

    best_fitness = float("inf")
    best_fitness_generation = 0
    population_reshuffle = False

    for generation in range(generations):
        # on verifie si on a atteint la convergence
        if np.std(fitness_scores) < convergence_threshold:
            best_individual = population[np.argmax(fitness_scores)]
            break
        # on selectionne les parents
        parents = select_parents(
            population,
            fitness_scores,
            selection_type=selection_type,
            tournament_size=tournament_size,
        )
        # on cree la nouvelle generation
        next_generation = []
        # on garde les meilleurs individus
        elite_count = int(elitism_rate * population_size)
        elite_indices = np.argsort(fitness_scores)[-elite_count:]
        next_generation.extend([population[i] for i in elite_indices])
        # on genere de nouveaux individus par crossover et mutation
        while len(next_generation) < population_size:
            parent_indices = np.random.choice(len(parents), 2, replace=False)
            parent1, parent2 = parents[parent_indices[0]], parents[parent_indices[1]]
            child = crossover(initial_image, parent1, parent2)
            child = mutate(initial_image, child, mutation_rate)
            next_generation.append(child)
        population = next_generation
        # on calcule les fitness de chaque individu
        fitness_scores = evaluate_population(population)
        # on ajuste la mutation rate
        mutation_rate = adjust_mutation_rate(mutation_rate, generation, generations)
        # on affiche le meilleur individu de la generation
        best_individual = population[np.argmax(fitness_scores)]
        current_best_fitness = max(fitness_scores)
        if verbose:
            print(
                f"Generation {generation + 1:>4}, best fitness: {current_best_fitness:0.4f}"
            )
        # on verifie si on a atteint un plateau
        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness
            best_fitness_generation = generation
            population_reshuffle = False
        # lorsqu'on atteint le plateau on garde le meilleur individu et on mute tous les autres
        if (
            generation - best_fitness_generation >= patience
            and not population_reshuffle
        ):
            population_reshuffle = True
            population = [best_individual] + [
                mutate(initial_image, best_individual, 1)
                for _ in range(population_size - 1)
            ]
            fitness_scores = evaluate_population(population)
        # on arrete la recherche si on n'a pas ameliore le meilleur individu depuis 2 * patience generations
        if generation - best_fitness_generation >= 2 * patience:
            best_individual = population[np.argmax(fitness_scores)]
            break

    return best_individual
