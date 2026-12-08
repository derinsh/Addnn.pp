#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <random>

#include "network.h"
#include "layer.h"
#include "feature.h"

using std::cout, std::endl;

int main(int argc, char *argv[]) {

  std::string filename;
  
  if (argc < 2 || (filename = argv[1]).empty()) {

    std::cout << "No dataset!" << std::endl;
    return 1;
  }

  std::ifstream file(filename);

  std::vector<IntFeature> infeats;
  std::vector<IntFeature> truefeats;

  if (file.is_open()) {

    std::string line;
    while (std::getline(file, line)) {

      std::istringstream ss (line);
      int x, y, z;
      if (ss >> x >> y >> z) {

        infeats.push_back(IntFeature (x, y) );
        truefeats.push_back(IntFeature(z));
      }
    }
  }
  std::cout << infeats[0].feature.size() << std::endl;

  // Epoch

  constexpr int n_epochs = 20;

  cout << "features: " << infeats.size() << endl;

  std::random_device rnd;
  std::mt19937 gen(rnd());

  //std::normal_distribution<float> gaus (1.0, 0.1);

  std::vector<float> total_loss (n_epochs);

  for (int epoch = 0; epoch < n_epochs; epoch++) {

    std::shuffle(infeats.begin(), infeats.end(), gen);

    std::vector<float> losses (infeats.size());

    for ( size_t i = 0; i < infeats.size(); i++ ) {

      Tensor input (infeats[i].feature);
      Layer hidden_layer (10, 32, 1);
      Tensor h1 (32);
      Relu relu_layer (32);
      Tensor h2 (32);
      Layer linear (32, 19, 1);
      Tensor logits (19);
      Softmax soft (19);
      Tensor output (19);
      Loss loss_layer (19, truefeats[i].feature);
      Tensor loss (1);
  

      // std::cout << output.data[i] << " " << output.data.size()
      //   << std::endl;


      hidden_layer.forward(input.data, h1.data);
      relu_layer.forward(h1.data, h2.data);
      linear.forward(h2.data, logits.data);
      soft.forward(logits.data, output.data);
      loss_layer.forward(output.data, loss.data);

      losses[i] = loss.data[0];
      //output.data = hidden.out_vector;

        // for (float &h : h2.data) {
        // cout << h << endl;
        // }

        // for (float &logit : logits.data) {
        // std::cout << logit << std::endl;
        // }

      std::cout << "I: " << i << " " << output.data[0] << " " << logits.data[0] << " " << loss.data[0]
        << std::endl;

      loss_layer.backward(output.data, loss.data);
      cout << "loss done" << endl;
      soft.backward(logits.data, output.data);
      cout << "soft done" << endl;
      linear.backward(h2.data, logits.data);
      cout << "lin done" << endl;
      relu_layer.backward(h1.data, h2.data);
      cout << "relu done" << endl;
      hidden_layer.backward(input.data, h1.data);
      cout << "all done" << endl;

      cout << "Loss(1) = " << input.data[0] << endl; 
    }

    total_loss[epoch] = std::accumulate(losses.begin(), losses.end(), 0.0);
  }

  return 0;
}
