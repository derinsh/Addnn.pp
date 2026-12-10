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
  // std::cout << infeats[0].feature.size() << std::endl;

  //infeats.erase(infeats.begin() + 3, infeats.begin() + 10);
  //truefeats.erase(truefeats.begin() + 3, truefeats.begin() + 10);
 
  std::vector<size_t> data_i (infeats.size());
  std::iota(data_i.begin(), data_i.end(), 0);

  // Epoch

  constexpr int n_epochs = 50;

  cout << "features: " << infeats.size() << endl;

  std::random_device rnd;
  std::mt19937 gen(rnd());

  std::vector<float> total_loss (n_epochs);

  constexpr int h_dim = 16;
  
  int in_dim = infeats[0].feature.size();
  int out_dim = truefeats[0].feature.size();

  // Learning layers
  Layer hidden_layer (in_dim, h_dim, 0.0);
  Layer linear (h_dim, 19, 0.0);

  // Tensors
  Tensor input (in_dim);
  Tensor h1 (h_dim);
  Tensor h2 (h_dim);
  Tensor logits (19);
  Tensor output (19);
  Tensor loss (1);

  // Funcs
  Relu relu_layer (h_dim);
  Softmax soft (19);
  // Loss loss_layer (19);

  float hits = 0.0;

  for (int epoch = 0; epoch < n_epochs; epoch++) {

    std::shuffle(data_i.begin(), data_i.end(), gen);

    float losses = 0.0;
    hits = 0.0;

    for ( size_t i = 0; i < infeats.size(); i++ ) {

      input.data = infeats[data_i[i]].feature;
      Loss loss_layer (19, truefeats[data_i[i]].feature);
  
      // std::cout << output.data[i] << " " << output.data.size()
      //   << std::endl;

      hidden_layer.forward(input.data, h1.data);
      relu_layer.forward(h1.data, h2.data);
      linear.forward(h2.data, logits.data);
      soft.forward(logits.data, output.data);
      loss_layer.forward(output.data, loss.data);

      //losses[i] = loss.data[0];
      losses += loss.data[0];
      //output.data = hidden.out_vector;

        // for (float &h : h2.data) {
        // cout << h << endl;
        // }

        // for (float &logit : logits.data) {
        // std::cout << logit << std::endl;
        // }

      //std::cout << "I: " << i << " " << output.data[0] << " " << logits.data[0] << " " << loss.data[0]
       // << std::endl;

      loss_layer.backward(output.data, loss.data);
      //cout << "loss done" << endl;
      soft.backward(logits.data, output.data);
      //cout << "soft done" << endl;
      linear.backward(h2.data, logits.data);
      //cout << "lin done" << endl;
      relu_layer.backward(h1.data, h2.data);
      //cout << "relu done" << endl;
      hidden_layer.backward(input.data, h1.data);
      //cout << "all done" << endl;

      //cout << "Loss(1) = " << input.data[0] << endl;
      hits += loss_layer.hits;
    }

    //total_loss[epoch] = std::accumulate(losses.begin(), losses.end(), 0.0);
    total_loss[epoch] = losses;
    //cout << total_loss[epoch] << endl;
    //cout << hits << endl;
  }

  cout << "Accuracy: " << hits << "%" << endl << endl;


  while (true) {

    cout << "Add two numbers" << endl;

    std::string line = "";

    while (std::getline(std::cin, line)) {

      std::istringstream is (line);

      int x, y;
      IntFeature *prompt = nullptr;

      while (is >> x >> y) {
        
        prompt = new IntFeature (x, y);
      }

      if (prompt == nullptr) {
        cout << "Error" << endl;
        return 1;
      }
      
      IntFeature predicted (0);

      Tensor input (prompt->feature);
      hidden_layer.forward(input.data, h1.data);
      relu_layer.forward(h1.data, h2.data);
      linear.forward(h2.data, logits.data);
      soft.forward(logits.data, predicted.feature);

      cout << "predicted: ";

      cout << predicted.decode() << endl;

    }
  }

  return 0;
}
