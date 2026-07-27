#include <iostream>
#include <vector>
#include <random>
#include <cmath>

class NeuralNetwork {
private:
    int input_size;
    int hidden_size;
    int output_size;

    std::vector<std::vector<float>> W1;
    std::vector<std::vector<float>> W2;
    std::vector<float> b1;
    std::vector<float> b2;

    float relu(float x) {
        return x > 0 ? x : 0;
    }

public:
    NeuralNetwork(int in, int hidden, int out)
        : input_size(in), hidden_size(hidden), output_size(out)
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

        W1.resize(hidden_size, std::vector<float>(input_size));
        W2.resize(output_size, std::vector<float>(hidden_size));

        b1.resize(hidden_size, 0.0f);
        b2.resize(output_size, 0.0f);

        for (auto &row : W1)
            for (auto &v : row)
                v = dist(rng);

        for (auto &row : W2)
            for (auto &v : row)
                v = dist(rng);
    }

    std::vector<float> forward(const std::vector<float>& x)
    {
        std::vector<float> hidden(hidden_size);

        for (int i = 0; i < hidden_size; i++)
        {
            float sum = b1[i];

            for (int j = 0; j < input_size; j++)
                sum += W1[i][j] * x[j];

            hidden[i] = relu(sum);
        }

        std::vector<float> output(output_size);

        for (int i = 0; i < output_size; i++)
        {
            float sum = b2[i];

            for (int j = 0; j < hidden_size; j++)
                sum += W2[i][j] * hidden[j];

            output[i] = sum;
        }

        return output;
    }
};

int main()
{
    const int INPUT = 128;
    const int HIDDEN = 1024;
    const int OUTPUT = 10;

    NeuralNetwork nn(INPUT, HIDDEN, OUTPUT);

    std::vector<float> sample(INPUT, 1.0f);

    auto y = nn.forward(sample);

    std::cout << "Output:\n";

    for (float v : y)
        std::cout << v << " ";

    std::cout << std::endl;
}
