def convert_dialogue_format(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        for line in infile:
            parts = line.strip().split(' +++$+++ ')
            if len(parts) == 5:
                speaker = parts[3]
                dialogue = parts[4]
                outfile.write(f"{speaker}: {dialogue}\n")

# Usage
convert_dialogue_format('./data/movie_lines.txt', './data/formatted_movie_lines.txt')
