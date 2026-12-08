#ifndef _LAYER_H
#define _LAYER_H

#include <vector>

class Layer {
public:
        Layer() {}
        Layer (int in_dim, int out_dim, int bias);

int in_dim;
int out_dim;
std::vector<float> bias;

std::vector<float> out_vector;

// Weights
// pxq * qxr = pxr
// Wx = y
// x = in_dim x 1
// W = out_dim x in_dim
std::vector<std::vector<float>> weights;

void init_w(int in, int out);
  
void forward(const std::vector<float> &in, std::vector<float> &out);

void matmul (const std::vector<float> &in, std::vector<float> &out);

void backward(std::vector<float> &in_vec, std::vector<float> &out_vector);

void optimize();
  
};

class Relu: public Layer {
    int dim;
    public:
        Relu (int dim) : dim(dim) {}
        void forward(const std::vector<float> &in, std::vector<float> &out);
        void backward(std::vector<float> &in, std::vector<float> &out);
};

class Softmax: public Layer {
        int dim;
    public:
        Softmax (int dim) : dim(dim) {}
        void forward(const std::vector<float> &in, std::vector<float> &out);
        void backward(std::vector<float> &in, std::vector<float> &out);
};

class Loss: public Layer {
  int in_dim;
  int out_dim;
  float seed = 0.0;
        std::vector<float> real;
    public:
  Loss (int in_dim, std::vector<float> real) : in_dim(in_dim), out_dim(1), real(real) {}
        void forward(const std::vector<float> &in, std::vector<float> &out);
        void backward(std::vector<float> &in, const std::vector<float> &out);
};


#endif
