#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <iomanip>

using namespace std;

double randWeight() {
    static random_device rd;
    static mt19937 gen(rd());
    static uniform_real_distribution<> dis(-1.0, 1.0);
    return dis(gen);
}

double tanh_derivative(double x) {
    return 1.0 - x * x;
}

class NeuralNetwork {
private:
    vector<vector<double>> w1;
    vector<vector<double>> w2;

    vector<double> b1;
    vector<double> b2;

public:
    NeuralNetwork(int input, int hidden, int output) {
        w1.resize(hidden, vector<double>(input));
        w2.resize(output, vector<double>(hidden));

        b1.resize(hidden);
        b2.resize(output);

        for (auto &row : w1)
            for (auto &v : row)
                v = randWeight();

        for (auto &row : w2)
            for (auto &v : row)
                v = randWeight();

        for (auto &v : b1)
            v = randWeight();

        for (auto &v : b2)
            v = randWeight();
    }

    double predict(double x) {
        vector<double> hidden(w1.size());

        for (size_t i = 0; i < hidden.size(); i++) {
            double sum = b1[i];
            sum += w1[i][0] * x;
            hidden[i] = tanh(sum);
        }

        double output = b2[0];

        for (size_t i = 0; i < hidden.size(); i++)
            output += hidden[i] * w2[0][i];

        return output;
    }

    void train(vector<pair<double,double>> &data,
               int epochs,
               double lr)
    {
        for(int epoch=0; epoch<epochs; epoch++)
        {
            double loss=0;

            for(auto sample : data)
            {
                double x=sample.first;
                double target=sample.second;

                vector<double> hidden(w1.size());
                vector<double> hidden_raw(w1.size());

                for(size_t i=0;i<hidden.size();i++)
                {
                    double sum=b1[i];
                    sum+=w1[i][0]*x;
                    hidden_raw[i]=sum;
                    hidden[i]=tanh(sum);
                }

                double output=b2[0];

                for(size_t i=0;i<hidden.size();i++)
                    output+=hidden[i]*w2[0][i];

                double error=output-target;
                loss+=error*error;

                double delta_out=error;

                for(size_t i=0;i<hidden.size();i++)
                {
                    double delta_hidden=
                        delta_out*w2[0][i]*
                        tanh_derivative(hidden[i]);

                    w1[i][0]-=lr*delta_hidden*x;
                    b1[i]-=lr*delta_hidden;

                    w2[0][i]-=lr*delta_out*hidden[i];
                }

                b2[0]-=lr*delta_out;
            }

            if(epoch%200==0)
            {
                cout<<"Epoch "
                    <<setw(5)<<epoch
                    <<" Loss = "
                    <<loss/data.size()
                    <<endl;
            }
        }
    }
};

int main()
{
    vector<pair<double,double>> dataset;

    for(double x=-3.14;x<=3.14;x+=0.05)
        dataset.push_back({x,sin(x)});

    NeuralNetwork nn(1,16,1);

    nn.train(dataset,3000,0.01);

    cout<<"\nTesting\n\n";

    for(double x=-3.14;x<=3.14;x+=0.5)
    {
        double pred=nn.predict(x);

        cout
        <<"x="<<setw(6)<<fixed<<setprecision(2)<<x
        <<"  pred="<<setw(8)<<setprecision(4)<<pred
        <<"  real="<<setw(8)<<sin(x)
        <<endl;
    }

    return 0;
}
