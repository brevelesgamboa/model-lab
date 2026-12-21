#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -d node_modules/onnxruntime-web ] || [ ! -f node_modules/@tensorflow/tfjs/dist/tf.min.js ]; then
  echo "Installing local browser ML runtimes (ONNX Runtime Web + TensorFlow.js)..."
  npm ci
fi
npm run build
npm start
