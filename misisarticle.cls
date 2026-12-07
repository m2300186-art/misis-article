% misisarticle.cls --- запасная реализация по описанию из README
% (sadekovlar/misis-article-latex). Если появится доступ к оригиналу,
% замените этот файл оригинальным misisarticle.cls --- article.tex менять не нужно.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{misisarticle}[2026/12/07 MISIS article (replica)]

\LoadClass[10pt,twocolumn,a4paper]{article}

\RequirePackage{geometry}
\geometry{top=1.9cm,bottom=2.54cm,left=1.57cm,right=1.57cm,columnsep=0.635cm}

\RequirePackage{amsmath,amssymb}
\RequirePackage{fontspec}
\RequirePackage{polyglossia}
\setmainlanguage{russian}
\setotherlanguage{english}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{%
  \IfFontExistsTF{Liberation Serif}{\setmainfont{Liberation Serif}}{\setmainfont{TeX Gyre Termes}}}
\RequirePackage{booktabs}
\RequirePackage{graphicx}
\RequirePackage{etoolbox}
\RequirePackage[nospace]{cite}

% --- переносы отключены ---
\hyphenpenalty=10000 \exhyphenpenalty=10000
\lefthyphenmin=62 \righthyphenmin=62
\tolerance=3000 \emergencystretch=3em

\setlength{\parindent}{0.51cm}
\setlength{\parskip}{0pt}
\setlength{\columnsep}{0.635cm}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{8pt plus 2pt minus 2pt}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}

% --- коды ---
\newcommand{\grnti}[1]{\gdef\@grnti{#1}}
\newcommand{\asjc}[1]{\gdef\@asjc{#1}}
\newcommand{\oecd}[1]{\gdef\@oecd{#1}}
\gdef\@grnti{}\gdef\@asjc{}\gdef\@oecd{}

% --- авторы ---
\newcounter{misisauthors}
\newcommand{\misisauthor}[4]{%
  \stepcounter{misisauthors}%
  \expandafter\gdef\csname misisauth@\arabic{misisauthors}\endcsname{%
    {\large #1}\\ #2\\ #3\\ #4}}

% --- аннотация и ключевые слова ---
\gdef\@misisabstract{}\gdef\@misiskeywords{}
\renewcommand{\abstract}[1]{\gdef\@misisabstract{#1}}
\newcommand{\setabstract}[1]{\gdef\@misisabstract{#1}}
\newcommand{\keywords}[1]{\gdef\@misiskeywords{#1}}
\newcommand{\setkeywords}[1]{\gdef\@misiskeywords{#1}}

\newcommand{\@misisauthorblock}{%
  \@tempcnta=1
  \@whilenum\@tempcnta<\numexpr\value{misisauthors}+1\relax\do{%
    \begin{minipage}[t]{0.47\textwidth}\centering\normalsize
      \csname misisauth@\the\@tempcnta\endcsname
    \end{minipage}%
    \ifodd\@tempcnta\hfill\else\par\vspace{6pt}\fi
    \advance\@tempcnta\@ne}%
}

\renewcommand{\@maketitle}{%
  \newpage\null
  \begin{flushleft}\normalsize
    \ifx\@grnti\@empty\else ГРНТИ \@grnti\par\fi
    \ifx\@asjc\@empty\else ASJC \@asjc\par\fi
    \ifx\@oecd\@empty\else OECD \@oecd\par\fi
  \end{flushleft}
  \vskip 6pt
  \begin{center}
    {\fontsize{24}{28}\selectfont \@title\par}
    \vskip 14pt
  \end{center}
  \ifnum\value{misisauthors}>0 \@misisauthorblock\fi
  \vskip 10pt
}

\renewcommand{\maketitle}{%
  \twocolumn[\@maketitle]%
  \thispagestyle{plain}%
  \par\noindent
  \ifx\@misisabstract\@empty\else{\bfseries Аннотация\,---\,\@misisabstract\par}\fi
  \ifx\@misiskeywords\@empty\else\vskip 4pt{\bfseries Ключевые слова\,---\,\@misiskeywords\par}\fi
  \vskip 6pt
  \global\let\maketitle\relax
}

% --- заголовки разделов ---
\renewcommand{\thesection}{\Roman{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\renewcommand{\section}{\@startsection{section}{1}{\z@}%
  {1.2ex plus .4ex minus .2ex}{0.8ex plus .2ex}%
  {\centering\normalfont\normalsize\MakeUppercase}}
\renewcommand{\subsection}{\@startsection{subsection}{2}{\z@}%
  {1ex plus .3ex minus .2ex}{0.5ex plus .2ex}%
  {\normalfont\normalsize\itshape}}
\def\@seccntformat#1{\csname the#1\endcsname.\quad}
\renewcommand{\refname}{Литература}

% --- подписи ---
\renewcommand{\thetable}{\Roman{table}}
\renewcommand{\figurename}{Рис.}
\renewcommand{\tablename}{Таблица}
\long\def\@makecaption#1#2{%
  \vskip 4pt
  \small
  \sbox\@tempboxa{#1. #2}%
  \ifdim\wd\@tempboxa>\hsize
    \begin{center}#1. #2\end{center}%
  \else
    \global\@minipagefalse
    \hb@xt@\hsize{\hfil\box\@tempboxa\hfil}%
  \fi
  \vskip 4pt}

% --- литература ---
\AtBeginEnvironment{thebibliography}{\footnotesize}

% --- списки компактнее ---
\renewcommand{\@listI}{\leftmargin=1.2em\topsep=2pt\parsep=0pt\itemsep=0pt\partopsep=0pt}
\let\@listi\@listI

\pagestyle{plain}
\endinput
