#ifndef _FEATURE_H
#define _FEATURE_H

#include <vector>
#define _N_DIM_IN 10
#define _N_DIM_OUT 19

class IntFeature;

class IntFeature {
public:
  IntFeature(int first, int second) {
    feature = std::vector<float> (_N_DIM_IN);
    feature = one_hot(feature, first);
    feature = one_hot(feature, second);
  }

  IntFeature(int first) {

    feature = std::vector<float>(_N_DIM_OUT);

    feature = one_hot(feature, first);
  }

  std::vector<float> one_hot (std::vector<float> &v, int input) {

    //std::vector v = std::vector<int> (_N_DIM_IN);

    // I
    v[input] += 1.0;
    return v;
  }

  std::vector<float> feature;
};


#endif
