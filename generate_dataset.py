import random
import json

random.seed(42)
# Physics general questions
def generate_force_problem(problem_id):
    mass = random.randint(1,20)
    acceleration = random.randint(1,10)
    force = mass * acceleration

    problem = {
        "id": problem_id,
        "category": "physics",
        "topic": "newtons_second_law",
        "difficulty": "easy",
        "question": (
            f"An object with a mass of {mass} kg "
            f"accelerates at {acceleration} m/s^2. "
            "Calculate the net force in newtons."
        ),
        "answer": force,
        "unit": "N",
        "formula": "F = m * a",
        "tolerance": 0.001
    }

    return problem


def generate_momentum_problem(problem_id):
    mass = random.randint(1, 50)
    velocity = random.randint(1, 30)

    momentum = mass * velocity

    return {
        "id": problem_id,
        "category": "physics",
        "topic": "momentum",
        "difficulty": "easy",
        "question": (
            f"An object with a mass of {mass} kg "
            f"moves at {velocity} m/s. "
            "Calculate its momentum in kg*m/s."
        ),
        "answer": momentum,
        "unit": "kg*m/s",
        "formula": "p = m * v",
        "tolerance": 0.001
    }

def generate_kinetic_energy_problem(problem_id):
    mass = random.randint(1, 50)
    velocity = random.randint(1, 20)

    energy = 0.5 * mass * velocity**2

    return {
        "id": problem_id,
        "category": "physics",
        "topic": "kinetic_energy",
        "difficulty": "intermediate",
        "question": (
            f"An object of mass {mass} kg moves "
            f"at a velocity of {velocity} m/s. "
            "Calculate its kinetic energy in joules."
        ),
        "answer": energy,
        "unit": "J",
        "formula": "KE = 0.5 * m * v**2",
        "tolerance": 0.001
    }

def generate_acceleration_problem(problem_id):
    initial_velocity = random.randint(0, 30)
    final_velocity = random.randint(0, 30)
    time = random.randint(1, 10)

    acceleration = (final_velocity - initial_velocity) / time

    return {
        "id": problem_id,
        "category": "physics",
        "topic": "acceleration",
        "difficulty": "intermediate",
        "question": (
            f"An object's velocity changes from "
            f"{initial_velocity} m/s to {final_velocity} m/s "
            f"in {time} seconds. Calculate its acceleration "
            "in m/s^2, rounded to three decimal places."
        ),
        "answer": round(acceleration, 3),
        "unit": "m/s^2",
        "formula": "a = (vf - vi) / t",
        "tolerance": 0.0005
    }

# Chemistry questions
def generate_moles_problem(problem_id):
    substance, molar_mass = random.choice([
        ("water", 18),
        ("carbon dioxide", 44),
        ("sodium chloride", 58.44),
        ("glucose", 180.16)
    ])

    mass = random.randint(10, 200)
    moles = mass / molar_mass

    return {
        "id": problem_id,
        "category": "chemistry",
        "topic": "moles",
        "difficulty": "easy",
        "question": (
            f"A sample contains {mass} g of {substance}, "
            f"with a molar mass of {molar_mass} g/mol. "
            "Calculate the number of moles, "
            "rounded to three decimal places."
        ),
        "answer": round(moles, 3),
        "unit": "mol",
        "formula": "n = m / M",
        "tolerance": 0.0005
    }

def generate_molarity_problem(problem_id):
    moles = random.randint(1, 20) / 10
    volume_ml = random.randint(1, 20) * 50

    volume_l = volume_ml / 1000
    concentration = moles / volume_l

    return {
        "id": problem_id,
        "category": "chemistry",
        "topic": "molarity",
        "difficulty": "intermediate",
        "question": (
            f"A solution contains {moles} mol of solute "
            f"in a total volume of {volume_ml} mL. "
            "Calculate its molar concentration in mol/L, "
            "rounded to three decimal places."
        ),
        "answer": round(concentration, 3),
        "unit": "mol/L",
        "formula": "C = n / (V_ml / 1000)",
        "tolerance": 0.0005
    }

def generate_dilution_problem(problem_id):
    initial_concentration = random.randint(1, 20) / 10
    initial_volume = random.randint(1, 10) * 50

    dilution_factor = random.randint(2, 10)
    final_volume = initial_volume * dilution_factor

    final_concentration = (
        initial_concentration * initial_volume
    ) / final_volume

    return {
        "id": problem_id,
        "category": "chemistry",
        "topic": "dilution",
        "difficulty": "intermediate",
        "question": (
            f"A {initial_volume} mL solution has an initial "
            f"concentration of {initial_concentration} mol/L. "
            f"It is diluted with water to a final volume "
            f"of {final_volume} mL. "
            "Calculate the final concentration in mol/L, "
            "rounded to three decimal places."
        ),
        "answer": round(final_concentration, 3),
        "unit": "mol/L",
        "formula": "C2 = C1 * V1 / V2",
        "tolerance": 0.0005
    }

def generate_mass_concentration_problem(problem_id):
    substance, molar_mass = random.choice([
        ("sodium chloride", 58.44),
        ("glucose", 180.16),
        ("potassium chloride", 74.55)
    ])

    mass = random.randint(1, 20)
    volume_ml = random.randint(5, 20) * 50

    moles = mass / molar_mass
    volume_l = volume_ml / 1000
    concentration = moles / volume_l

    return {
        "id": problem_id,
        "category": "chemistry",
        "topic": "mass_to_molarity",
        "difficulty": "intermediate",
        "question": (
            f"{mass} g of {substance}, with a molar mass "
            f"of {molar_mass} g/mol, is dissolved to make "
            f"{volume_ml} mL of solution. "
            "Calculate the molar concentration in mol/L, "
            "rounded to three decimal places."
        ),
        "answer": round(concentration, 3),
        "unit": "mol/L",
        "formula": "C = (m / M) / (V_ml / 1000)",
        "tolerance": 0.0005
    }

#Unit Conversions
def generate_mass_conversion_problem(problem_id):
    mass_mg = random.randint(100, 50000)

    return {
        "id": problem_id,
        "category": "unit_conversion",
        "topic": "mass_conversion",
        "difficulty": "easy",
        "question": (
            f"Convert {mass_mg} milligrams to grams."
        ),
        "answer": mass_mg / 1000,
        "unit": "g",
        "formula": "g = mg / 1000",
        "tolerance": 0.000001
    }


def generate_temperature_problem(problem_id):
    celsius = random.randint(-40, 150)
    fahrenheit = celsius * 9 / 5 + 32

    return {
        "id": problem_id,
        "category": "unit_conversion",
        "topic": "temperature",
        "difficulty": "easy",
        "question": (
            f"Convert {celsius} degrees Celsius "
            "to degrees Fahrenheit."
        ),
        "answer": round(fahrenheit, 3),
        "unit": "degF",
        "formula": "F = C * 9 / 5 + 32",
        "tolerance": 0.0005
    }


def generate_speed_conversion_problem(problem_id):
    speed = random.randint(10, 150)

    return {
        "id": problem_id,
        "category": "unit_conversion",
        "topic": "speed_conversion",
        "difficulty": "intermediate",
        "question": (
            f"Convert {speed} km/h to m/s, "
            "rounded to three decimal places."
        ),
        "answer": round(speed / 3.6, 3),
        "unit": "m/s",
        "formula": "m/s = km/h / 3.6",
        "tolerance": 0.0005
    }


def generate_density_conversion_problem(problem_id):
    density = random.randint(5, 200) / 10

    return {
        "id": problem_id,
        "category": "unit_conversion",
        "topic": "density_conversion",
        "difficulty": "intermediate",
        "question": (
            f"A material has a density of {density} g/cm^3. "
            "Convert its density to kg/m^3."
        ),
        "answer": round(density * 1000, 3),
        "unit": "kg/m^3",
        "formula": "kg/m^3 = g/cm^3 * 1000",
        "tolerance": 0.0005
    }

# Scientific mathematics
def generate_percentage_error_problem(problem_id):
    actual = random.randint(10, 200)
    measured = actual + random.choice([-1, 1]) * random.randint(1, 9)

    error = abs(measured - actual) / actual * 100

    return {
        "id": problem_id,
        "category": "scientific_math",
        "topic": "percentage_error",
        "difficulty": "easy",
        "question": (
            f"The accepted value of a measurement is {actual}, "
            f"but an experiment produces {measured}. "
            "Calculate the absolute percentage error, "
            "rounded to three decimal places."
        ),
        "answer": round(error, 3),
        "unit": "%",
        "formula": "error = abs(measured - actual) / actual * 100",
        "tolerance": 0.0005
    }


def generate_fraction_problem(problem_id):
    total = random.randint(10, 40) * 10
    successful = random.randint(1, total - 1)

    proportion = successful / total

    return {
        "id": problem_id,
        "category": "scientific_math",
        "topic": "experimental_proportion",
        "difficulty": "easy",
        "question": (
            f"Out of {total} experimental trials, "
            f"{successful} produced a positive result. "
            "Calculate the proportion of positive results, "
            "rounded to four decimal places."
        ),
        "answer": round(proportion, 4),
        "unit": "dimensionless",
        "formula": "proportion = successful / total",
        "tolerance": 0.00005
    }


def generate_scientific_notation_problem(problem_id):
    coefficient_1 = random.randint(2, 9)
    coefficient_2 = random.randint(2, 9)
    exponent_1 = random.randint(-6, -3)
    exponent_2 = random.randint(2, 6)

    value_1 = coefficient_1 * 10**exponent_1
    value_2 = coefficient_2 * 10**exponent_2

    answer = value_1 * value_2

    return {
        "id": problem_id,
        "category": "scientific_math",
        "topic": "scientific_notation",
        "difficulty": "intermediate",
        "question": (
            f"Calculate ({coefficient_1} x 10^{exponent_1}) "
            f"multiplied by "
            f"({coefficient_2} x 10^{exponent_2})."
        ),
        "answer": answer,
        "unit": "dimensionless",
        "formula": "answer = value_1 * value_2",
        "tolerance": abs(answer) * 0.000001
    }


def generate_standard_deviation_problem(problem_id):
    measurements = [
        random.randint(10, 50)
        for _ in range(5)
    ]

    mean = sum(measurements) / len(measurements)

    variance = sum(
        (x - mean)**2 for x in measurements
    ) / len(measurements)

    standard_deviation = variance**0.5

    return {
        "id": problem_id,
        "category": "scientific_math",
        "topic": "population_standard_deviation",
        "difficulty": "hard",
        "question": (
            f"An experiment produces the following measurements: "
            f"{measurements}. "
            "Calculate the population standard deviation, "
            "rounded to three decimal places."
        ),
        "answer": round(standard_deviation, 3),
        "unit": "dimensionless",
        "formula": "sigma = sqrt(sum((x - mean)^2) / N)",
        "tolerance": 0.0005
    }

# Scientific reasoning
def generate_population_growth_problem(problem_id):
    initial_population = random.randint(100, 1000)
    growth_rate = random.randint(5, 30)
    periods = random.randint(3, 8)

    population = initial_population * (
        1 + growth_rate / 100
    )**periods

    return {
        "id": problem_id,
        "category": "scientific_reasoning",
        "topic": "exponential_growth",
        "difficulty": "intermediate",
        "question": (
            f"A bacterial culture initially contains "
            f"{initial_population} cells. "
            f"The population increases by {growth_rate}% "
            f"every hour. Assuming constant exponential growth, "
            f"estimate the population after {periods} hours. "
            "Round to the nearest whole number."
        ),
        "answer": round(population),
        "unit": "cells",
        "formula": "P = P0 * (1 + r)^t",
        "tolerance": 0
    }


def generate_radioactive_decay_problem(problem_id):
    initial_mass = random.randint(20, 200)
    half_life = random.randint(2, 10)
    elapsed_time = half_life * random.randint(2, 6)

    remaining_mass = initial_mass * (
        0.5**(elapsed_time / half_life)
    )

    return {
        "id": problem_id,
        "category": "scientific_reasoning",
        "topic": "radioactive_decay",
        "difficulty": "intermediate",
        "question": (
            f"A radioactive sample initially has a mass "
            f"of {initial_mass} g and a half-life of "
            f"{half_life} hours. "
            f"Calculate the mass of the undecayed radioactive "
            f"material after {elapsed_time} hours, "
            "rounded to three decimal places."
        ),
        "answer": round(remaining_mass, 3),
        "unit": "g",
        "formula": "m = m0 * 0.5^(t / half_life)",
        "tolerance": 0.0005
    }


def generate_energy_efficiency_problem(problem_id):
    power = random.randint(100, 1000)
    time_minutes = random.randint(5, 60)
    efficiency = random.randint(40, 90)

    input_energy = power * time_minutes * 60
    useful_energy = input_energy * efficiency / 100

    return {
        "id": problem_id,
        "category": "scientific_reasoning",
        "topic": "energy_efficiency",
        "difficulty": "hard",
        "question": (
            f"A machine consumes electrical power at {power} W "
            f"for {time_minutes} minutes. "
            f"Its energy conversion efficiency is {efficiency}%. "
            "Calculate the useful energy produced in kilojoules, "
            "rounded to three decimal places."
        ),
        "answer": round(useful_energy / 1000, 3),
        "unit": "kJ",
        "formula": "E = P * t_minutes * 60 * efficiency / 100 / 1000",
        "tolerance": 0.0005
    }


def generate_solution_mixture_problem(problem_id):
    concentration_1 = random.randint(1, 20) / 10
    concentration_2 = random.randint(1, 20) / 10

    volume_1 = random.randint(1, 10) * 50
    volume_2 = random.randint(1, 10) * 50
    added_water = random.randint(1, 10) * 50

    total_moles = (
        concentration_1 * volume_1 / 1000
        + concentration_2 * volume_2 / 1000
    )

    total_volume = (
        volume_1 + volume_2 + added_water
    ) / 1000

    final_concentration = total_moles / total_volume

    return {
        "id": problem_id,
        "category": "scientific_reasoning",
        "topic": "solution_mixing_and_dilution",
        "difficulty": "hard",
        "question": (
            f"A {volume_1} mL solution of sodium chloride "
            f"has a concentration of {concentration_1} mol/L. "
            f"It is mixed with {volume_2} mL of another "
            f"sodium chloride solution at {concentration_2} mol/L. "
            f"Then {added_water} mL of pure water is added. "
            "Assuming additive volumes and no solute loss, "
            "calculate the final molar concentration in mol/L, "
            "rounded to three decimal places."
        ),
        "answer": round(final_concentration, 3),
        "unit": "mol/L",
        "formula": "C = (C1*V1 + C2*V2) / (V1 + V2 + Vwater)",
        "tolerance": 0.0005
    }

problems = []

generators = {
    "physics": [
        generate_force_problem,
        generate_momentum_problem,
        generate_kinetic_energy_problem,
        generate_acceleration_problem
    ],
    "chemistry": [
        generate_moles_problem,
        generate_molarity_problem,
        generate_dilution_problem,
        generate_mass_concentration_problem
    ],
    "unit_conversion": [
        generate_mass_conversion_problem,
        generate_temperature_problem,
        generate_speed_conversion_problem,
        generate_density_conversion_problem
    ],
    "scientific_math": [
        generate_percentage_error_problem,
        generate_fraction_problem,
        generate_scientific_notation_problem,
        generate_standard_deviation_problem
    ],
    "scientific_reasoning": [
        generate_population_growth_problem,
        generate_radioactive_decay_problem,
        generate_energy_efficiency_problem,
        generate_solution_mixture_problem
    ]
}

seen_questions = set()

for category, category_generators in generators.items():

    category_count = 0

    for generator in category_generators:
        generated = 0

        while generated < 5:

            problem_id = f"{category}_{category_count + 1:03d}"
            problem = generator(problem_id)

            if problem["question"] in seen_questions:
                continue

            seen_questions.add(problem["question"])
            problems.append(problem)

            category_count += 1
            generated += 1


# Validate the dataset
assert len(problems) == 100
assert len(set(p["id"] for p in problems)) == 100
assert len(seen_questions) == 100


# Save the dataset
with open("data/scientific_problems.json", "w") as file:
    json.dump(problems, file, indent=4)


# Display dataset summary
print(f"Total problems generated: {len(problems)}")

for category in generators:
    count = sum(
        p["category"] == category for p in problems
    )
    print(f"{category}: {count}")

print("Dataset saved to data/scientific_problems.json")