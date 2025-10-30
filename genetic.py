import random
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

TARGET_IMAGE_PATH = "target1.png"

UPSCALED_SIZE = (100, 100)
PIXELATED_SIZE = (25, 25)

BLOCK_H = UPSCALED_SIZE[0] // PIXELATED_SIZE[0]
BLOCK_W = UPSCALED_SIZE[1] // PIXELATED_SIZE[1]

N_POPULATION = 10
N_GENERATIONS = 10000
MUTATION_RATE = 0.01
ELITISM_COUNT = 3
UPDATE_GENES = 100

target_pil = Image.open(TARGET_IMAGE_PATH).resize(UPSCALED_SIZE, Image.LANCZOS).convert("RGB")
TARGET_NP = np.array(target_pil, dtype=np.float64)

class Individual:
    def __init__(self):
        self.genes = np.random.randint(0, 256, (PIXELATED_SIZE[0], PIXELATED_SIZE[1], 3)).astype(np.float64)
        self.fitness = -1

    def render_upscaled(self) -> np.ndarray:
        return np.repeat(self.genes, BLOCK_H, axis=0).repeat(BLOCK_W, axis=1)

    def calculate_fitness(self):
        rendered_np = self.render_upscaled()
        self.fitness = np.sum(np.square(rendered_np - TARGET_NP))

def create_initial_population():
    return [Individual() for i in range(N_POPULATION)]

def selection(parents):
    contenders = random.sample(parents, 2)
    return (contenders[0], contenders[1])

def crossover(parent1: Individual, parent2: Individual) -> Individual:
    child = Individual()
    crossover_point = random.randint(1, PIXELATED_SIZE[0] - 1)
    
    child.genes[:crossover_point, :] = parent1.genes[:crossover_point, :]
    child.genes[crossover_point:, :] = parent2.genes[crossover_point:, :]
    return child

def mutate(individual: Individual):
    for r in range(PIXELATED_SIZE[0]):
        for c in range(PIXELATED_SIZE[1]):
            if random.random() < MUTATION_RATE:
                channel = random.randint(0, 2)
                mutation_value = individual.genes[r, c, channel] + random.randint(-30, 30)
                individual.genes[r, c, channel] = np.clip(mutation_value, 0, 255)

def main():
    print("Creating initial population...")
    population = create_initial_population()

    #Graph
    plt.ion()
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].imshow(target_pil)
    ax[0].set_title("Original")
    ax[0].axis('off')

    initial_render = population[0].render_upscaled().astype(np.uint8)
    img_plot = ax[1].imshow(initial_render)
    ax[1].set_title("Generation: 0")
    ax[1].axis('off')
    
    fig.suptitle("Image approximation")
    plt.show()

    print("Starting evolution...")
    for gen in range(N_GENERATIONS):
        for ind in population:
            ind.calculate_fitness()

        population.sort(key=lambda ind: ind.fitness)
        
        if gen % UPDATE_GENES == 0:
            best_individual = population[0]
            
            best_render = best_individual.render_upscaled().astype(np.uint8)
            
            img_plot.set_data(best_render)
            ax[1].set_title(f"Generation: {gen} | Fitness: {best_individual.fitness:,.0f}")
            
            plt.draw()
            plt.pause(0.01)

        next_generation = []
        parents=population[:ELITISM_COUNT]
        next_generation.extend(parents)
        
        while len(next_generation) < N_POPULATION:
            parent1, parent2 = selection(parents)
            child = crossover(parent1, parent2)
            mutate(child)
            next_generation.append(child)
            
        population = next_generation

    best_individual = population[0]
    best_render = best_individual.render_upscaled().astype(np.uint8)
    img_plot.set_data(best_render)
    ax[1].set_title(f"Generation: {N_GENERATIONS} | Fitness: {best_individual.fitness:,.0f}")
    plt.draw()
    plt.pause(0.01)

    print("Evolution ended! Close the plot window to exit.")
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()