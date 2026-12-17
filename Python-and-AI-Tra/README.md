# Python and AI Tra

This repo is where I'm putting my practice work for Python, data analysis, and AI.
Right now it has one project — a Titanic EDA notebook. More will get added as I go.

## What's in here

```
titanic_eda.ipynb      - the notebook
titanic_cleaned.csv    - cleaned version of the data
README.md              - this file
```

## Titanic EDA

I took the Kaggle Titanic dataset (891 passengers, 12 columns) and did an
exploratory analysis on it. The question was simple: who survived and why.

The notebook goes through:

- basic shape of the data and missing values
- survival by gender
- survival by passenger class
- gender x class together
- age distribution and survival by age group
- embarkation port
- fare
- family size
- cabin deck (pulled the first letter out of the Cabin column)
- a correlation matrix of the numeric columns

Every section has a plot and a short note about what the plot shows.

### What I found

A few things stood out:

- Gender made the biggest difference. About 74% of women survived vs 19% of men.
- Class mattered a lot too. 1st class ~63%, 2nd ~47%, 3rd ~24%.
- Those two overlap. A 1st class woman had the best odds, a 3rd class man the worst.
- Kids under ~12 did better than adults.
- Cherbourg had a higher survival rate than the other ports, but that's because
  more 1st class passengers boarded there. Not really about the port.
- Higher fare = higher survival, again because of class.
- Small families (2-4 people) survived more often than solo travellers or big families.
- Passengers with a known cabin deck (A-D) survived more than ones with missing cabin.
- Missing data: Age is ~20% missing, Cabin is ~77% missing. I imputed Age by
  class median and turned Cabin into a deck letter. Embarked had 2 missing rows.

### Files it reads and writes

- Reads `train.csv` if it's there, otherwise downloads the Titanic CSV from a
  public mirror.
- Writes `titanic_cleaned.csv` at the end.

### To run it

```bash
pip install pandas matplotlib jupyter
jupyter notebook titanic_eda.ipynb
```

## Next

- Try a logistic regression or random forest on the cleaned data
- Extract a title from the Name column (Mr, Mrs, Miss, etc.) as a feature
- Check how much the deck feature actually helps

## Author

Naval Magdum
GitHub: [Naval721](https://github.com/Naval721)
