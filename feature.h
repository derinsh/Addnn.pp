#ifndef _FEATURE_H
#define _FEATURE_H

#include <cstddef>
#include <vector>
#include <algorithm>
#define _N_DIM_IN 10
#define _N_DIM_OUT 19

class Feature {
public:
  std::nullptr_t data;
  Feature();
};

class IntFeature {
public:
    IntFeature() {}
    IntFeature(int first, int second) {
      feature = std::vector<float> (_N_DIM_IN);
      feature = one_hot(feature, first);
      feature = one_hot(feature, second);
    }
    IntFeature(int first) {
      feature = std::vector<float>(_N_DIM_OUT);
      feature = one_hot(feature, first);
    }
    std::vector<float> feature;

    std::vector<float> one_hot (std::vector<float> &v, int input) {
      // I
      v[input] += 1.0;
      return v;
    }

    int decode () {
      return std::distance(feature.begin(), std::find(feature.begin(), feature.end(), *std::max_element(feature.begin(), feature.end())));
    }
};

class FloatFeature : public IntFeature {
public:
  FloatFeature(int first, int second) {
    feature = std::vector<float> (1, 0.0 + first + second);
  }
};

#endif
