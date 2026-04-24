import os

def gather_movie_names(root_dir):
    file_paths = []
    for root, _, files in os.walk(root_dir):
        for file in files:
            file_paths.append(os.path.join(root, file))

    movie_name_set = set()

    