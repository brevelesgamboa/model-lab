// Total-variation regularizer for shared TFJS feature previews. Call inside tf.tidy().
export function calcTvLoss(tf, image) {
  const [, h, w, c] = image.shape;
  const diffY = tf.sub(
    tf.slice(image, [0, 1, 0, 0], [1, h - 1, w, c]),
    tf.slice(image, [0, 0, 0, 0], [1, h - 1, w, c]),
  );
  const diffX = tf.sub(
    tf.slice(image, [0, 0, 1, 0], [1, h, w - 1, c]),
    tf.slice(image, [0, 0, 0, 0], [1, h, w - 1, c]),
  );
  return tf.add(tf.mean(tf.square(diffY)), tf.mean(tf.square(diffX)));
}
