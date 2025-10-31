/*
perceptron_digits.c
Simple multiclass perceptron for tiny ASCII 8x8 digit patterns (digits 0..3).
No external ML libs. Manual ASCII->numbers converter included.

How it matches your toy algorithm:
 - Each class (digit) has its own weight vector and bias (like many copies of your single neuron).
 - Forward: compute score_j = dot(w_j, x) + b_j for each class j.
 - Prediction: choose class with highest score (argmax).
 - Update (perceptron rule): if pred != true, w_true += lr * x ; w_pred -= lr * x ; adjust biases.
 - Repeat over dataset (epochs) — same loop as your "make output 10" but for categories.

This example uses 8x8 small patterns for brevity (so you can edit ASCII art easily).
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define W 8
#define H 8
#define NPIX (W * H)
#define NCLASSES 10 /* digits 0..9 in this demo */
#define MAX_SAMPLES 50

typedef struct
{
    double pixels[NPIX]; /* flattened 8x8 grayscale (0.0 - 1.0) */
    int label;           /* 0..NCLASSES-1 */
} Sample;

/* Tiny training set: ASCII 8x8 for digits 0..3 (very simple shapes) */
/* Use '.' for blank (0) and '#' for filled (1). Each pattern is 8 lines */
const char *digit0[H] = {
    ".######.",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    ".######."};

const char *digit1[H] = {
    "...##...",
    "..#.#...",
    ".#..#...",
    "....#...",
    "....#...",
    "....#...",
    "....#...",
    "..#####."};

const char *digit2[H] = {
    ".######.",
    "#......#",
    "......#.",
    ".....#..",
    "...##...",
    "..#.....",
    ".#......",
    "########"};

const char *digit3[H] = {
    ".######.",
    "#......#",
    "......#.",
    "...###..",
    "......#.",
    "......#.",
    "#.....#.",
    ".#####.."};

const char *digit4[H] = {
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    "########",
    "......#.",
    "......#.",
    "......#."};

const char *digit5[H] = {
    "########",
    "#.......",
    "#.......",
    "#######.",
    "......#.",
    "......#.",
    "#.....#.",
    ".#####.."};

const char *digit6[H] = {
    ".######.",
    "#......#",
    "#.......",
    "#######.",
    "#......#",
    "#......#",
    "#......#",
    ".######."};

const char *digit7[H] = {
    "########",
    "......#.",
    ".....#..",
    "....#...",
    "...#....",
    "..#.....",
    ".#......",
    "#......."};

const char *digit8[H] = {
    ".######.",
    "#......#",
    "#......#",
    ".######.",
    "#......#",
    "#......#",
    "#......#",
    ".######."};

const char *digit9[H] = {
    ".######.",
    "#......#",
    "#......#",
    "#......#",
    ".#######",
    "......#.",
    "#.....#.",
    ".#####.."};

/* You can extend with more patterns; keep labels 0..NCLASSES-1 */

/* Variations of digits for better training */
const char *digit0_var[H] = {
    "..####..",
    ".#....#.",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    ".#....#.",
    "..####.."};

const char *digit1_var[H] = {
    "....#...",
    "...##...",
    "....#...",
    "....#...",
    "....#...",
    "....#...",
    "....#...",
    "..#####."};

const char *digit8_var[H] = {
    ".######.",
    "#......#",
    "#......#",
    "#......#",
    ".######.",
    "#......#",
    "#......#",
    ".######."};

/* Add a function to add noise/variations to patterns */
void add_noise(const double src[NPIX], double dest[NPIX], double noise_level)
{
    for (int i = 0; i < NPIX; i++)
    {
        double noise = ((double)rand() / RAND_MAX - 0.5) * noise_level;
        dest[i] = src[i] + noise;
        if (dest[i] < 0.0)
            dest[i] = 0.0;
        if (dest[i] > 1.0)
            dest[i] = 1.0;
    }
}

/* Load a specific test digit from file (digits 0-9) */
int load_test_digit(const char *filename, int digit_num, double pixels[NPIX])
{
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        printf("Could not open file: %s\n", filename);
        return 0;
    }

    char line[32];
    int current_digit = 0;
    int line_in_digit = 0;
    char pattern[H][W + 1];

    while (fgets(line, sizeof(line), file))
    {
        // Remove newline
        char *nl = strchr(line, '\n');
        if (nl)
            *nl = '\0';

        // Skip empty lines
        if (strlen(line) == 0)
            continue;

        // Store the pattern line
        strncpy(pattern[line_in_digit], line, W);
        pattern[line_in_digit][W] = '\0';

        // Pad with dots if needed
        for (int i = strlen(line); i < W; i++)
        {
            pattern[line_in_digit][i] = '.';
        }

        line_in_digit++;

        // If we've read 8 lines, we have a complete digit
        if (line_in_digit == H)
        {
            if (current_digit == digit_num)
            {
                // Convert to pixels
                int idx = 0;
                for (int r = 0; r < H; r++)
                {
                    for (int c = 0; c < W; c++)
                    {
                        pixels[idx++] = (pattern[r][c] == '#') ? 1.0 : 0.0;
                    }
                }
                fclose(file);
                return 1; // Success
            }
            current_digit++;
            line_in_digit = 0;
        }
    }

    fclose(file);
    return 0; // Digit not found
}

void ascii_to_pixels(const char *ascii[H], double out[NPIX])
{
    int idx = 0;
    for (int r = 0; r < H; ++r)
    {
        const char *line = ascii[r];
        for (int c = 0; c < W; ++c)
        {
            char ch = line[c];
            if (ch == '#')
                out[idx++] = 1.0;
            else
                out[idx++] = 0.0; /* treat any other as blank */
        }
    }
}

void print_image_from_pixels(const double pixels[NPIX])
{
    for (int r = 0, idx = 0; r < H; ++r)
    {
        for (int c = 0; c < W; ++c, ++idx)
        {
            putchar(pixels[idx] > 0.5 ? '#' : '.');
        }
        putchar('\n');
    }
}

/* Dot product */
double dot(const double a[], const double b[], int n)
{
    double s = 0.0;
    for (int i = 0; i < n; ++i)
        s += a[i] * b[i];
    return s;
}

/* Add scaled x into dest: dest += scale * x */
void add_scaled(double dest[], const double x[], int n, double scale)
{
    for (int i = 0; i < n; ++i)
        dest[i] += scale * x[i];
}

/* Initialize weights small random */
void init_weights(double Wmat[NCLASSES][NPIX], double bias[NCLASSES])
{
    srand((unsigned)time(NULL));
    for (int j = 0; j < NCLASSES; ++j)
    {
        for (int i = 0; i < NPIX; ++i)
        {
            /* small random in [-0.1,0.1] */
            Wmat[j][i] = ((double)rand() / RAND_MAX) * 0.2 - 0.1;
        }
        bias[j] = ((double)rand() / RAND_MAX) * 0.2 - 0.1;
    }
}

/* Predict with confidence - returns prediction and confidence score */
int predict_with_confidence(const double Wmat[NCLASSES][NPIX], const double bias[NCLASSES], const double x[NPIX], double *confidence)
{
    double scores[NCLASSES];
    double best = -1e300;
    double second_best = -1e300;
    int bestc = 0;

    /* Calculate all scores */
    for (int c = 0; c < NCLASSES; ++c)
    {
        scores[c] = dot(Wmat[c], x, NPIX) + bias[c];
        if (scores[c] > best)
        {
            second_best = best;
            best = scores[c];
            bestc = c;
        }
        else if (scores[c] > second_best)
        {
            second_best = scores[c];
        }
    }

    /* Confidence is the margin between best and second-best */
    *confidence = best - second_best;
    return bestc;
}

/* Predict argmax score (no softmax needed for perceptron update) */
int predict(const double Wmat[NCLASSES][NPIX], const double bias[NCLASSES], const double x[NPIX])
{
    double best = -1e300;
    int bestc = 0;
    for (int c = 0; c < NCLASSES; ++c)
    {
        double s = dot(Wmat[c], x, NPIX) + bias[c];
        if (s > best)
        {
            best = s;
            bestc = c;
        }
    }
    return bestc;
}

/* Train perceptron with dataset samples[nsamples]; returns number of mistakes in last epoch */
int train_perceptron(Sample samples[], int nsamples, double Wmat[NCLASSES][NPIX], double bias[NCLASSES], double lr, int epochs)
{
    for (int e = 0; e < epochs; ++e)
    {
        int mistakes = 0;
        for (int i = 0; i < nsamples; ++i)
        {
            Sample *s = &samples[i];
            int pred = predict(Wmat, bias, s->pixels);
            if (pred != s->label)
            {
                /* Perceptron multiclass update:
                   w_true += lr * x ; w_pred -= lr * x ; bias adjustments too */
                add_scaled(Wmat[s->label], s->pixels, NPIX, lr);
                add_scaled(Wmat[pred], s->pixels, NPIX, -lr);
                bias[s->label] += lr;
                bias[pred] -= lr;
                mistakes++;
            }
        }
        /* Show progress every 1 epoch (you can reduce frequency) */
        printf("Epoch %3d  mistakes: %d\n", e + 1, mistakes);

        if (mistakes == 0)
            break; /* converged on training set */
    }
    /* return final mistakes count (not used) */
    int final_mistakes = 0;
    for (int i = 0; i < nsamples; ++i)
        if (predict(Wmat, bias, samples[i].pixels) != samples[i].label)
            final_mistakes++;
    return final_mistakes;
}

/* Simple demo to show prediction and weights */
int main(void)
{
    printf("Perceptron digits demo (tiny 8x8 patterns). Classes: 0..%d\n\n", NCLASSES - 1);

    Sample samples[MAX_SAMPLES];
    int nsamples = 0;

    /* Build dataset from the ASCII patterns */
    ascii_to_pixels(digit0, samples[nsamples].pixels);
    samples[nsamples].label = 0;
    nsamples++;
    ascii_to_pixels(digit1, samples[nsamples].pixels);
    samples[nsamples].label = 1;
    nsamples++;
    ascii_to_pixels(digit2, samples[nsamples].pixels);
    samples[nsamples].label = 2;
    nsamples++;
    ascii_to_pixels(digit3, samples[nsamples].pixels);
    samples[nsamples].label = 3;
    nsamples++;
    ascii_to_pixels(digit4, samples[nsamples].pixels);
    samples[nsamples].label = 4;
    nsamples++;
    ascii_to_pixels(digit5, samples[nsamples].pixels);
    samples[nsamples].label = 5;
    nsamples++;
    ascii_to_pixels(digit6, samples[nsamples].pixels);
    samples[nsamples].label = 6;
    nsamples++;
    ascii_to_pixels(digit7, samples[nsamples].pixels);
    samples[nsamples].label = 7;
    nsamples++;
    ascii_to_pixels(digit8, samples[nsamples].pixels);
    samples[nsamples].label = 8;
    nsamples++;
    ascii_to_pixels(digit9, samples[nsamples].pixels);
    samples[nsamples].label = 9;
    nsamples++;

    /* Add variations to increase dataset size and robustness */
    ascii_to_pixels(digit0_var, samples[nsamples].pixels);
    samples[nsamples].label = 0;
    nsamples++;

    ascii_to_pixels(digit1_var, samples[nsamples].pixels);
    samples[nsamples].label = 1;
    nsamples++;

    ascii_to_pixels(digit8_var, samples[nsamples].pixels);
    samples[nsamples].label = 8;
    nsamples++;

    /* Add slightly noisy versions of some key patterns */
    double temp_pixels[NPIX];

    /* Noisy version of digit 0 */
    ascii_to_pixels(digit0, temp_pixels);
    add_noise(temp_pixels, samples[nsamples].pixels, 0.1);
    samples[nsamples].label = 0;
    nsamples++;

    /* Noisy version of digit 8 */
    ascii_to_pixels(digit8, temp_pixels);
    add_noise(temp_pixels, samples[nsamples].pixels, 0.1);
    samples[nsamples].label = 8;
    nsamples++;

    /* (Optional) you could duplicate / jitter these samples to increase dataset size */

    printf("Training samples: %d\n", nsamples);

    double Wmat[NCLASSES][NPIX];
    double bias[NCLASSES];
    init_weights(Wmat, bias);

    /* Show initial predictions */
    printf("\nInitial predictions on training samples:\n");
    for (int i = 0; i < nsamples; ++i)
    {
        printf("Sample %d true=%d pred=%d\n", i, samples[i].label, predict(Wmat, bias, samples[i].pixels));
    }

    /* Train */
    double lr = 0.3;  /* slightly lower learning rate for stability */
    int epochs = 100; /* more epochs for better convergence */
    printf("\nStarting training (lr=%.2f epochs=%d)\n", lr, epochs);
    int remaining = train_perceptron(samples, nsamples, Wmat, bias, lr, epochs);
    printf("Training done. Training-set mistakes after training: %d\n\n", remaining);

    /* Show final predictions and print the learned weight "image" for each class */
    for (int c = 0; c < NCLASSES; ++c)
    {
        printf("Class %d bias=%.4f  prediction examples:\n", c, bias[c]);
        /* Visualize weight vector as image (positive weights printed '#') */
        double vmax = 0.0;
        for (int i = 0; i < NPIX; ++i)
            if (fabs(Wmat[c][i]) > vmax)
                vmax = fabs(Wmat[c][i]);
        for (int r = 0, idx = 0; r < H; ++r)
        {
            for (int col = 0; col < W; ++col, ++idx)
            {
                double v = Wmat[c][idx];
                if (v > 0.2 * vmax)
                    putchar('#');
                else if (v < -0.2 * vmax)
                    putchar('.');
                else
                    putchar(' ');
            }
            putchar('\n');
        }
        putchar('\n');
    }

    printf("Predictions on training samples after training:\n");
    for (int i = 0; i < nsamples; ++i)
    {
        int p = predict(Wmat, bias, samples[i].pixels);
        printf(" sample %d true=%d pred=%d\n", i, samples[i].label, p);
    }

    /***** Now test with digits from file *****/
    printf("\nNow pick a test digit from file (test_digits.txt):\n");
    printf("Enter digit number (0-9): ");

    int choice;
    if (scanf("%d", &choice) != 1 || choice < 0 || choice > 9)
    {
        printf("Invalid input. Please enter 0-9.\n");
        return 0;
    }

    double x_in[NPIX];
    if (!load_test_digit("test_digits.txt", choice, x_in))
    {
        printf("Could not load digit %d from file.\n", choice);
        return 0;
    }

    printf("\nTest digit %d loaded:\n", choice);
    print_image_from_pixels(x_in);

    double confidence;
    int pred = predict_with_confidence(Wmat, bias, x_in, &confidence);
    printf("\nModel prediction: %d (classes 0..%d)\n", pred, NCLASSES - 1);
    printf("Confidence score: %.3f (higher = more confident)\n", confidence);

    /* Show top 3 predictions for debugging */
    printf("\nTop 3 predictions:\n");
    double scores[NCLASSES];
    for (int c = 0; c < NCLASSES; c++)
    {
        scores[c] = dot(Wmat[c], x_in, NPIX) + bias[c];
    }

    /* Simple bubble sort to find top 3 */
    for (int i = 0; i < 3; i++)
    {
        int best_idx = 0;
        for (int j = 1; j < NCLASSES; j++)
        {
            if (scores[j] > scores[best_idx])
            {
                best_idx = j;
            }
        }
        printf("  %d. Digit %d (score: %.3f)\n", i + 1, best_idx, scores[best_idx]);
        scores[best_idx] = -1e300; /* mark as used */
    }

    return 0;
}