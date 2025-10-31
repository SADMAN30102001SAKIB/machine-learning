/*
regression_example.c
Simple linear regression using a single neuron/perceptron.
Demonstrates predicting continuous values (not classes).

This shows the difference between:
- Classification: "Which class is this?" (digitPrediction.c)
- Regression: "What exact value should this be?" (this file)

Example: Predicting house prices based on [size, bedrooms, age]
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define NUM_FEATURES 3 // [size, bedrooms, age]
#define NUM_SAMPLES 10

typedef struct
{
    double features[NUM_FEATURES]; // Input: [size, bedrooms, age]
    double target;                 // Output: house price
} RegressionSample;

// Training data: House features → Price
RegressionSample training_data[NUM_SAMPLES] = {
    {{1000, 2, 5}, 150000}, // 1000 sqft, 2 bedrooms, 5 years old → $150k
    {{1200, 3, 3}, 180000}, // 1200 sqft, 3 bedrooms, 3 years old → $180k
    {{800, 1, 10}, 120000}, // 800 sqft, 1 bedroom, 10 years old → $120k
    {{1500, 4, 2}, 220000}, // 1500 sqft, 4 bedrooms, 2 years old → $220k
    {{900, 2, 8}, 130000},  // 900 sqft, 2 bedrooms, 8 years old → $130k
    {{1800, 5, 1}, 280000}, // 1800 sqft, 5 bedrooms, 1 year old → $280k
    {{1100, 3, 6}, 160000}, // 1100 sqft, 3 bedrooms, 6 years old → $160k
    {{1300, 3, 4}, 190000}, // 1300 sqft, 3 bedrooms, 4 years old → $190k
    {{700, 1, 15}, 100000}, // 700 sqft, 1 bedroom, 15 years old → $100k
    {{2000, 6, 0}, 350000}  // 2000 sqft, 6 bedrooms, brand new → $350k
};

// Single neuron for regression
typedef struct
{
    double weights[NUM_FEATURES]; // One weight per feature
    double bias;                  // Single bias term
} RegressionNeuron;

// Initialize weights and bias randomly
void init_neuron(RegressionNeuron *neuron)
{
    srand(42); // Fixed seed for reproducible results

    for (int i = 0; i < NUM_FEATURES; i++)
    {
        neuron->weights[i] = ((double)rand() / RAND_MAX) * 0.002 - 0.001; // Small random values
    }
    neuron->bias = ((double)rand() / RAND_MAX) * 0.002 - 0.001;

    printf("Initial weights: [%.6f, %.6f, %.6f]\n",
           neuron->weights[0], neuron->weights[1], neuron->weights[2]);
    printf("Initial bias: %.6f\n\n", neuron->bias);
}

// Forward pass: compute prediction
double predict_price(RegressionNeuron *neuron, double features[NUM_FEATURES])
{
    double output = neuron->bias;

    // Weighted sum: w1*x1 + w2*x2 + w3*x3 + bias
    for (int i = 0; i < NUM_FEATURES; i++)
    {
        output += neuron->weights[i] * features[i];
    }

    return output;
}

// Train the neuron using gradient descent
void train_regression(RegressionNeuron *neuron, double learning_rate, int epochs)
{
    printf("Training regression neuron...\n");
    printf("Learning rate: %.6f\n", learning_rate);
    printf("Epochs: %d\n\n", epochs);

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        double total_error = 0.0;

        // Process each training sample
        for (int i = 0; i < NUM_SAMPLES; i++)
        {
            RegressionSample *sample = &training_data[i];

            // Forward pass
            double prediction = predict_price(neuron, sample->features);

            // Calculate error
            double error = prediction - sample->target;
            total_error += error * error; // Squared error

            // Backward pass (gradient descent)
            // Update weights: w = w - lr * error * x
            for (int j = 0; j < NUM_FEATURES; j++)
            {
                neuron->weights[j] -= learning_rate * error * sample->features[j];
            }

            // Update bias: b = b - lr * error
            neuron->bias -= learning_rate * error;
        }

        // Calculate mean squared error
        double mse = total_error / NUM_SAMPLES;

        // Print progress every 1000 epochs
        if (epoch % 1000 == 0)
        {
            printf("Epoch %5d: MSE = %.2f\n", epoch, mse);
        }

        // Early stopping if error is very small
        if (mse < 1000000.0)
        { // $1000 average error
            printf("Converged at epoch %d with MSE = %.2f\n", epoch, mse);
            break;
        }
    }

    printf("\nFinal weights: [%.6f, %.6f, %.6f]\n",
           neuron->weights[0], neuron->weights[1], neuron->weights[2]);
    printf("Final bias: %.2f\n\n", neuron->bias);
}

// Test the trained neuron
void test_regression(RegressionNeuron *neuron)
{
    printf("=== TESTING TRAINED REGRESSION NEURON ===\n\n");

    printf("Training Data Results:\n");
    printf("%-15s %-10s %-10s %-10s %-15s %-15s %-10s\n",
           "Size(sqft)", "Bedrooms", "Age(yrs)", "Actual($)", "Predicted($)", "Error($)", "Error%");
    printf("---------------------------------------------------------------------------------\n");

    double total_error = 0.0;

    for (int i = 0; i < NUM_SAMPLES; i++)
    {
        RegressionSample *sample = &training_data[i];
        double prediction = predict_price(neuron, sample->features);
        double error = fabs(prediction - sample->target);
        double error_percent = (error / sample->target) * 100.0;

        total_error += error;

        printf("%-15.0f %-10.0f %-10.0f %-10.0f %-15.0f %-15.0f %-10.2f%%\n",
               sample->features[0], sample->features[1], sample->features[2],
               sample->target, prediction, error, error_percent);
    }

    double avg_error = total_error / NUM_SAMPLES;
    printf("\nAverage prediction error: $%.2f\n\n", avg_error);
}

// Test on new, unseen houses
void test_new_houses(RegressionNeuron *neuron)
{
    printf("=== TESTING ON NEW, UNSEEN HOUSES ===\n\n");

    // Test cases: [size, bedrooms, age]
    double test_houses[][NUM_FEATURES] = {
        {1400, 3, 5},  // Medium house, 5 years old
        {600, 1, 20},  // Small, old apartment
        {2500, 7, 0},  // Large, brand new house
        {1000, 2, 12}, // Small house, older
        {1600, 4, 3}   // Large house, newer
    };

    char *descriptions[] = {
        "Medium house, 5 years old",
        "Small, old apartment",
        "Large, brand new house",
        "Small house, older",
        "Large house, newer"};

    int num_tests = sizeof(test_houses) / (NUM_FEATURES * sizeof(double));

    printf("Predicting prices for new houses:\n");
    printf("%-15s %-10s %-10s %-15s %s\n", "Size(sqft)", "Bedrooms", "Age(yrs)", "Predicted($)", "Description");
    printf("---------------------------------------------------------------------------------\n");

    for (int i = 0; i < num_tests; i++)
    {
        double prediction = predict_price(neuron, test_houses[i]);

        printf("%-15.0f %-10.0f %-10.0f %-15.0f %s\n",
               test_houses[i][0], test_houses[i][1], test_houses[i][2],
               prediction, descriptions[i]);
    }
}

// Show the learned relationship
void explain_model(RegressionNeuron *neuron)
{
    printf("\n=== LEARNED RELATIONSHIP ===\n\n");

    printf("The neuron learned this formula:\n");
    printf("Price = %.2f * Size + %.2f * Bedrooms + %.2f * Age + %.2f\n\n",
           neuron->weights[0], neuron->weights[1], neuron->weights[2], neuron->bias);

    printf("Interpretation:\n");
    if (neuron->weights[0] > 0)
    {
        printf("• Each sqft increases price by $%.2f\n", neuron->weights[0]);
    }
    else
    {
        printf("• Each sqft decreases price by $%.2f\n", -neuron->weights[0]);
    }

    if (neuron->weights[1] > 0)
    {
        printf("• Each bedroom increases price by $%.2f\n", neuron->weights[1]);
    }
    else
    {
        printf("• Each bedroom decreases price by $%.2f\n", -neuron->weights[1]);
    }

    if (neuron->weights[2] > 0)
    {
        printf("• Each year of age increases price by $%.2f\n", neuron->weights[2]);
    }
    else
    {
        printf("• Each year of age decreases price by $%.2f\n", -neuron->weights[2]);
    }

    printf("• Base price (when all features are 0): $%.2f\n", neuron->bias);
}

int main()
{
    printf("🏠 HOUSE PRICE REGRESSION NEURAL NETWORK 🏠\n");
    printf("=============================================\n\n");

    printf("This demonstrates REGRESSION (predicting continuous values)\n");
    printf("vs CLASSIFICATION (predicting discrete categories)\n\n");

    // Initialize neuron
    RegressionNeuron neuron;
    init_neuron(&neuron);

    // Train the neuron
    double learning_rate = 0.0000001; // Very small for house prices (large numbers)
    int epochs = 10000;
    train_regression(&neuron, learning_rate, epochs);

    // Test on training data
    test_regression(&neuron);

    // Test on new houses
    test_new_houses(&neuron);

    // Explain what the model learned
    explain_model(&neuron);

    printf("\n=== REGRESSION vs CLASSIFICATION COMPARISON ===\n");
    printf("• REGRESSION (this program): Predicts exact house prices ($150k, $200k, etc.)\n");
    printf("• CLASSIFICATION (digitPrediction.c): Predicts categories (digit 0, 1, 2, etc.)\n");
    printf("• REGRESSION uses 1 neuron for continuous output\n");
    printf("• CLASSIFICATION uses multiple neurons (winner-takes-all)\n\n");

    return 0;
}
