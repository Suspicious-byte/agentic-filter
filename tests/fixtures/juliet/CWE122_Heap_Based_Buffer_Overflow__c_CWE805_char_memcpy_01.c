/* TEMPLATE GENERATED TESTCASE FILE
Filename: CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_01.c
*/

#include "std_testcase.h"

typedef struct _twoIntsStruct
{
    int intOne;
    int intTwo;
} twoIntsStruct;

#ifndef OMITBAD

void CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_01_bad()
{
    char * data;
    data = (char *)malloc(50 * sizeof(char));
    if (data == NULL) { exit(-1); }
    {
        char source[100];
        memset(source, 'C', 100 - 1);
        source[100 - 1] = '\0';
        /* POTENTIAL FLAW: source is larger than data */
        memcpy(data, source, 100 * sizeof(char));
        data[100 - 1] = '\0';
        printLine(data);
        free(data);
    }
}

#endif /* OMITBAD */

#ifndef OMITGOOD

static void goodG2B()
{
    char * data;
    data = (char *)malloc(100 * sizeof(char));
    if (data == NULL) { exit(-1); }
    {
        char source[100];
        memset(source, 'C', 100 - 1);
        source[100 - 1] = '\0';
        memcpy(data, source, 100 * sizeof(char));
        data[100 - 1] = '\0';
        printLine(data);
        free(data);
    }
}

void CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_01_good()
{
    goodG2B();
}

#endif /* OMITGOOD */
