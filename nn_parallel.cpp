#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <omp.h>

using namespace std;

inline float relu(float x) {
    return x > 0 ? x : 0;
}

int main(int argc, char* argv[]) {
    int input_size  = 1024;
    int hidden_size = 1024;
    int output_size = 10;

    vector<float> input(input_size);
    vector<float> weights1(input_size * hidden_size);
    vector<float> weights2(hidden_size * output_size);
    vector<float> hidden(hidden_size);
    vector<float> output(output_size);

    for (auto &x : input) x = rand() / (float)RAND_MAX;
    for (auto &w : weights1) w = rand() / (float)RAND_MAX;
    for (auto &w : weights2) w = rand() / (float)RAND_MAX;

    // Parallel forward pass: input -> hidden
    #pragma omp parallel for
    for (int i = 0; i < hidden_size; i++) {
        float sum = 0.0f;
        for (int j = 0; j < input_size; j++) {
            sum += input[j] * weights1[i * input_size + j];
        }
        hidden[i] = relu(sum);
    }

    // Parallel forward pass: hidden -> output
    #pragma omp parallel for
    for (int i = 0; i < output_size; i++) {
        float sum = 0.0f;
        for (int j = 0; j < hidden_size; j++) {
            sum += hidden[j] * weights2[i * hidden_size + j];
        }
        output[i] = sum;
    }

    cout << "Output[0]: " << output[0] << endl;
    return 0;
}
