# Instruction slides (transcribed from slides 60-65)

Text copy of the screenshots in this folder.

## Slide 60: Proposed work plan

RESEARCH!

- **Days 1, 2:** prepare software configuration, read Cootes' article on AAMs, analyze source code provided by lecturer, fix bugs if needed.
- **Days 2, 3, 4:** try to compete with baseline facial expression classifier (AAM+SVM) using Keras-based CNN: try different layer configurations, adjust performance metrics, get inspired by retrieving research articles, etc.
- **Days 4, 5:** implement gender recognition classifier, complete demonstrations and prepare 5 minutes presentation for Day 6.
- **Day 6:** presentations in front of class.

## Slide 61: Tools

- Your brains
- Cohn-Kanade facial expression dataset
- Google Scholar
- Python with Scikit-learn, Orange, Keras...
- Powerpoint, Impress and/or Beamer

## Slide 62: Setup and source code

- Action: download lecture data on moodle
- Action: read worksheet
- Action: configure Python (uv) environment
- Action: read Cootes' article on AAMs
- Action: analyze source code provided, fix bugs if needed:
  - Recommendation: don't be afraid, be patient
  - Recommendation: have several readings, from global to fine understanding. Use source code to understand article. Use article to understand source code
  - Recommendation: describe all standalone scripts (`__name__ == '__main__'`)
  - Recommendation: test classification on Orange Data Mining
    - `cohn-kanade-organised-aam-emotion.ows`

## Slide 63: Facial expression classifier

- Action: implement facial expression classifier using Keras
  - Recommendation: browse Keras documentation and tutorials
  - Recommendation: take a look at code snippet `cnn_emotion.py`
  - Recommendation: define a convenient workflow, don't run learning on all examples from the dataset until everything is set to work
  - Recommendation: you are allowed to resize texture data
  - Recommendation: what is *class imbalance*?
  - Recommendation: what is *transfer learning*?
  - Recommendation: find inspiration in Keras tutorials or research articles (e.g. Google Scholar) to define a CNN layer configuration

## Slide 64: Presentation

- Action: prepare 5 minutes presentation for Day 6
  - Recommendation: cite references, at least the original Cootes article and the articles you found
  - Recommendation: your method has advantages over state of art, describe them
  - Recommendation: you must compare/benchmark with previous methods, use the same evaluation metrics
  - Recommendation: Few words with strong conviction are better than a fast, exhaustive overview of your work

## Slide 65: All actions

- Recommendation: have a work plan, define coarse-to-fine tasks, estimate per-task durations
