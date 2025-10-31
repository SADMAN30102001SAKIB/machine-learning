#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NUM_INPUTS 3   // [size, agility, independence]
#define NUM_NEURONS 2  // 0=CAT detector, 1=DOG detector
#define NUM_SAMPLES 20 // 10 cats + 10 dogs
#define EPOCHS 5000
#define LEARNING_RATE 0.1

// Training data structure
typedef struct
{
    double features[NUM_INPUTS];
    int label; // 0=cat, 1=dog
} Animal;

// Network structure
typedef struct
{
    double weights[NUM_NEURONS][NUM_INPUTS];
    double bias[NUM_NEURONS];
} TwoNeuronNetwork;

// Prediction result
typedef struct
{
    char animal[10];
    double confidence;
    double outputs[NUM_NEURONS];
} Prediction;

// Generate random number between 0 and 1
double random_double()
{
    return (double)rand() / RAND_MAX;
}

// Generate normal distribution (Box-Muller transform)
double random_normal(double mean, double stddev)
{
    static int has_spare = 0;
    static double spare;

    if (has_spare)
    {
        has_spare = 0;
        return spare * stddev + mean;
    }

    has_spare = 1;
    double u = random_double();
    double v = random_double();
    double mag = stddev * sqrt(-2.0 * log(u));
    spare = mag * cos(2.0 * M_PI * v);
    return mag * sin(2.0 * M_PI * v) + mean;
}

// Clamp value between min and max
double clamp(double value, double min, double max)
{
    if (value < min)
        return min;
    if (value > max)
        return max;
    return value;
}

// Print separator line
void print_separator(int length)
{
    for (int i = 0; i < length; i++)
    {
        printf("=");
    }
    printf("\n");
}

// Initialize network with random weights
void init_network(TwoNeuronNetwork *net)
{
    printf("🧠 INITIALIZING TWO-NEURON NETWORK\n");
    print_separator(50);

    for (int i = 0; i < NUM_NEURONS; i++)
    {
        for (int j = 0; j < NUM_INPUTS; j++)
        {
            net->weights[i][j] = random_normal(0.0, 0.5);
        }
        net->bias[i] = random_normal(0.0, 0.1);
    }

    printf("Neuron 0: CAT detector\n");
    printf("Neuron 1: DOG detector\n");
    printf("Winner-takes-all classification\n\n");
}

// Generate training data
void generate_training_data(Animal *animals)
{
    printf("🐱 CAT vs DOG NEURAL NETWORK 🐶\n");
    print_separator(50);

    // Cat base pattern: [size, agility, independence]
    double cat_base[NUM_INPUTS] = {0.3, 0.9, 0.8}; // Small, agile, independent

    // Dog base pattern: [size, agility, independence]
    double dog_base[NUM_INPUTS] = {0.7, 0.4, 0.2}; // Large, less agile, social

    printf("🐱 CAT PATTERNS (variations around [0.30, 0.90, 0.80]):\n");

    // Generate 10 cat variations
    for (int i = 0; i < 10; i++)
    {
        for (int j = 0; j < NUM_INPUTS; j++)
        {
            animals[i].features[j] = clamp(cat_base[j] + random_normal(0.0, 0.1), 0.0, 1.0);
        }
        animals[i].label = 0; // Cat = 0

        printf("Cat %d: [%.2f, %.2f, %.2f]\n",
               i + 1, animals[i].features[0], animals[i].features[1], animals[i].features[2]);
    }

    printf("\n🐶 DOG PATTERNS (variations around [0.70, 0.40, 0.20]):\n");

    // Generate 10 dog variations
    for (int i = 10; i < 20; i++)
    {
        for (int j = 0; j < NUM_INPUTS; j++)
        {
            animals[i].features[j] = clamp(dog_base[j] + random_normal(0.0, 0.1), 0.0, 1.0);
        }
        animals[i].label = 1; // Dog = 1

        printf("Dog %d: [%.2f, %.2f, %.2f]\n",
               i - 9, animals[i].features[0], animals[i].features[1], animals[i].features[2]);
    }

    printf("\nTotal training samples: %d\n", NUM_SAMPLES);
    printf("Cats: 10, Dogs: 10\n\n");
}

// Forward pass through network
void forward_pass(double *input, TwoNeuronNetwork *net, double *outputs)
{
    for (int i = 0; i < NUM_NEURONS; i++)
    {
        outputs[i] = net->bias[i];
        for (int j = 0; j < NUM_INPUTS; j++)
        {
            outputs[i] += input[j] * net->weights[i][j];
        }
    }
}

// Make prediction
Prediction predict_animal(double *input, TwoNeuronNetwork *net)
{
    Prediction pred;
    forward_pass(input, net, pred.outputs);

    // Winner-takes-all
    int winner = (pred.outputs[0] > pred.outputs[1]) ? 0 : 1;
    pred.confidence = pred.outputs[winner] - pred.outputs[1 - winner];

    if (winner == 0)
    {
        strcpy(pred.animal, "CAT");
    }
    else
    {
        strcpy(pred.animal, "DOG");
    }

    return pred;
}

// Train the network
void train_network(TwoNeuronNetwork *net, Animal *animals)
{
    print_separator(50);
    printf("🎯 TRAINING CAT vs DOG CLASSIFIER\n");
    print_separator(50);

    for (int epoch = 0; epoch < EPOCHS; epoch++)
    {
        double total_error = 0.0;

        for (int sample = 0; sample < NUM_SAMPLES; sample++)
        {
            double outputs[NUM_NEURONS];
            forward_pass(animals[sample].features, net, outputs);

            // Train each neuron
            for (int neuron = 0; neuron < NUM_NEURONS; neuron++)
            {
                double desired_output = (neuron == animals[sample].label) ? 10.0 : -10.0;
                double error = outputs[neuron] - desired_output;
                total_error += fabs(error);

                // Update weights
                for (int input = 0; input < NUM_INPUTS; input++)
                {
                    net->weights[neuron][input] -= LEARNING_RATE * error * animals[sample].features[input] * 0.01;
                }
                net->bias[neuron] -= LEARNING_RATE * error * 0.01;
            }
        }

        // Show progress every 1000 epochs
        if (epoch % 1000 == 0)
        {
            // Calculate accuracy
            int correct = 0;
            for (int i = 0; i < NUM_SAMPLES; i++)
            {
                Prediction pred = predict_animal(animals[i].features, net);
                char *true_animal = (animals[i].label == 0) ? "CAT" : "DOG";
                if (strcmp(pred.animal, true_animal) == 0)
                {
                    correct++;
                }
            }

            double accuracy = (double)correct / NUM_SAMPLES * 100.0;
            double avg_error = total_error / (NUM_SAMPLES * NUM_NEURONS);
            printf("Epoch %d: Accuracy = %.0f%%, Avg Error = %.2f\n", epoch, accuracy, avg_error);
        }
    }
}

// Test the trained network
void test_network(TwoNeuronNetwork *net, Animal *animals)
{
    printf("\n");
    print_separator(60);
    printf("🏆 FINAL CAT vs DOG CLASSIFICATION RESULTS\n");
    print_separator(60);

    int correct_predictions = 0;
    int cat_correct = 0, dog_correct = 0;

    for (int i = 0; i < NUM_SAMPLES; i++)
    {
        Prediction pred = predict_animal(animals[i].features, net);
        char *true_animal = (animals[i].label == 0) ? "CAT" : "DOG";
        int is_correct = (strcmp(pred.animal, true_animal) == 0);

        if (is_correct)
        {
            correct_predictions++;
            if (animals[i].label == 0)
                cat_correct++;
            else
                dog_correct++;
        }

        char status = is_correct ? '+' : 'X';
        printf("Sample %d: [%.2f, %.2f, %.2f] -> %s (Actual: %s) %c\n",
               i + 1, animals[i].features[0], animals[i].features[1], animals[i].features[2],
               pred.animal, true_animal, status);
    }

    double overall_accuracy = (double)correct_predictions / NUM_SAMPLES * 100.0;
    double cat_accuracy = (double)cat_correct / 10 * 100.0;
    double dog_accuracy = (double)dog_correct / 10 * 100.0;

    printf("\n📊 PERFORMANCE SUMMARY:\n");
    printf("Overall Accuracy: %.1f%% (%d/%d)\n", overall_accuracy, correct_predictions, NUM_SAMPLES);
    printf("Cat Detection: %.1f%% (%d/10)\n", cat_accuracy, cat_correct);
    printf("Dog Detection: %.1f%% (%d/10)\n", dog_accuracy, dog_correct);
}

// Test on new unseen animals
void test_unseen_animals(TwoNeuronNetwork *net)
{
    printf("\n");
    print_separator(50);
    printf("🔮 TESTING ON NEW, UNSEEN ANIMALS\n");
    print_separator(50);

    // Test cases: [size, agility, independence]
    double test_cases[][NUM_INPUTS] = {
        {0.25, 0.85, 0.75}, // Should be CAT
        {0.75, 0.35, 0.15}, // Should be DOG
        {0.5, 0.6, 0.5},    // Borderline case
        {0.2, 0.95, 0.9},   // Definitely CAT
        {0.8, 0.3, 0.1}     // Definitely DOG
    };

    char *descriptions[] = {
        "Should be CAT (small, agile, independent)",
        "Should be DOG (large, less agile, social)",
        "Borderline case - could be either",
        "Definitely CAT (tiny, super agile, very independent)",
        "Definitely DOG (big, slow, very social)"};

    for (int i = 0; i < 5; i++)
    {
        Prediction pred = predict_animal(test_cases[i], net);

        printf("Test %d: [%.2f, %.2f, %.2f] -> %s\n",
               i + 1, test_cases[i][0], test_cases[i][1], test_cases[i][2], pred.animal);
        printf("        Confidence: %.2f | %s\n", pred.confidence, descriptions[i]);
        printf("        Neuron outputs: CAT=%.2f, DOG=%.2f\n\n", pred.outputs[0], pred.outputs[1]);
    }

    printf("🎉 Two-neuron network successfully learned to distinguish cats from dogs!\n");
    printf("🧠 This demonstrates why multi-neuron networks work well for CLASSIFICATION!\n");
}

int main()
{
    // Seed random number generator
    srand(42); // Fixed seed for reproducible results

    // Initialize network and data
    TwoNeuronNetwork network;
    Animal training_animals[NUM_SAMPLES];

    // Generate training data
    generate_training_data(training_animals);

    // Initialize and train network
    init_network(&network);
    train_network(&network, training_animals);

    // Test the trained network
    test_network(&network, training_animals);

    // Test on unseen animals
    test_unseen_animals(&network);

    return 0;
}
