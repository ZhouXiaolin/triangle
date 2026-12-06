#include <MiniFB.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern const size_t width;
extern const size_t height;

void draw(unsigned char buffer[][4], const char *model);

int
main(int argc, char **argv) {
  const char *model = argc > 1 ? argv[1] : "20951_Mushroom_v2_NEW.obj";

  struct mfb_window *window = mfb_open("mushroom", width, height);
  if (!window) {
    fprintf(stderr, "cannot open window\n");
    return EXIT_FAILURE;
  }

  uint32_t *buffer = malloc(width * height * sizeof(*buffer));
  if (!buffer) {
    fprintf(stderr, "Failed to allocate memory\n");
    mfb_close(window);
    return EXIT_FAILURE;
  }

  do {
    draw((unsigned char (*)[4])buffer, model);
  } while (mfb_update(window, buffer) == MFB_STATE_OK && mfb_wait_sync(window));

  free(buffer);
  mfb_close(window);
  return EXIT_SUCCESS;
}
